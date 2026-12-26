// FaceEngine.swift
// Face recognition pipeline:
//   1. VNDetectFaceLandmarksRequest — detect + landmark points
//   2. CIAffineTransform            — align face (rotate eyes to horizontal, like MTCNN)
//   3. FaceNet512 (Core ML)         — 512-d face embedding (InceptionResnetV1 / VGGFace2)
//   4. Cosine similarity            — compare against enrolled embeddings (no training step)
// Fallback: VNGenerateImageFeaturePrintRequest jika model FaceNet tidak ada di bundle.

import Vision
import CoreML
import AppKit
import Combine

// MARK: - Model

struct FaceResult {
    var name:        String
    var boundingBox: CGRect
    var confidence:  Float     // 0–1
}

// MARK: - FaceEmbedder

/// Wraps the FaceNet512 Core ML model: aligned face CGImage → L2-normalized 512-d vector.
final class FaceEmbedder: @unchecked Sendable {

    static let inputSize = 160

    private let model: MLModel?

    var isAvailable: Bool { model != nil }

    init() {
        guard let url = Bundle.main.url(forResource: "FaceNet512", withExtension: "mlmodelc")
        else { model = nil; return }
        let config = MLModelConfiguration()
        config.computeUnits = .all
        model = try? MLModel(contentsOf: url, configuration: config)
    }

    func embed(_ face: CGImage) -> [Float]? {
        guard let model,
              let buffer = Self.pixelBuffer(from: face, size: Self.inputSize),
              let input  = try? MLDictionaryFeatureProvider(
                  dictionary: ["image": MLFeatureValue(pixelBuffer: buffer)]),
              let output = try? model.prediction(from: input),
              let arr    = output.featureValue(for: "embedding")?.multiArrayValue
        else { return nil }

        var v = (0..<arr.count).map { Float(truncating: arr[$0]) }
        // Model already normalizes, but re-normalize defensively
        let norm = sqrt(v.reduce(0) { $0 + $1 * $1 })
        if norm > 0 { v = v.map { $0 / norm } }
        return v
    }

    private static func pixelBuffer(from image: CGImage, size: Int) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        let attrs = [kCVPixelBufferCGImageCompatibilityKey: true,
                     kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary
        CVPixelBufferCreate(kCFAllocatorDefault, size, size,
                            kCVPixelFormatType_32ARGB, attrs, &pb)
        guard let buffer = pb else { return nil }

        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

        guard let ctx = CGContext(data: CVPixelBufferGetBaseAddress(buffer),
                                  width: size, height: size,
                                  bitsPerComponent: 8,
                                  bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue)
        else { return nil }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: size, height: size))
        return buffer
    }
}

// Embeddings already L2-normalized → dot product == cosine similarity
func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
    zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }
}

// MARK: - FaceEngine

final class FaceEngine: ObservableObject, @unchecked Sendable {

    // MARK: Published
    @Published var results:        [FaceResult] = []
    @Published var people:         [String: Int] = [:]
    @Published var isEnrolling     = false
    @Published var enrollProgress  = 0
    @Published var statusLog       = "Enroll wajah — langsung bisa dikenali tanpa training."
    @Published var usesFaceNet     = false

    let enrollTarget = 20

    /// Cosine similarity threshold (FaceNet/VGGFace2). Higher = stricter.
    private let similarityThreshold: Float = 0.75
    /// Minimum face width in pixels — tiny faces produce garbage embeddings.
    private let minFacePixels: CGFloat = 80

    // MARK: Private
    private let embedder    = FaceEmbedder()
    private var enrollName  = ""
    private var enrollBusy  = false
    private var recogBusy   = false
    private var frameSkip   = 0

    /// FaceNet embeddings per person — enrolling = storing vectors, no training step
    private var embeddings: [String: [[Float]]] = [:]

    /// Fallback path (only used when FaceNet512.mlmodelc is missing from the bundle)
    private var featurePrints: [String: [VNFeaturePrintObservation]] = [:]

    private let ciCtx = CIContext()

    // MARK: - URLs

    private var appDir: URL {
        let url = FileManager.default.urls(for: .applicationSupportDirectory,
                                           in: .userDomainMask)[0]
            .appendingPathComponent("FaceRecogMLX")
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    var facesDir: URL {
        let url = appDir.appendingPathComponent("faces")
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private var embeddingsURL: URL { appDir.appendingPathComponent("embeddings.json") }
    private var fpDataURL:     URL { appDir.appendingPathComponent("featureprints.json") }

    // MARK: - Startup

    func loadState() {
        usesFaceNet = embedder.isAvailable
        loadPeopleCounts()

        if usesFaceNet {
            loadEmbeddings()
            if embeddings.isEmpty && !people.isEmpty {
                rebuildEmbeddingsFromPhotos()
            } else if !embeddings.isEmpty {
                statusLog = "Siap! \(embeddings.count) orang — FaceNet embeddings."
            }
        } else {
            loadFeaturePrints()
            statusLog = featurePrints.isEmpty
                ? "⚠️ FaceNet512 tidak ada di bundle — fallback ke feature print."
                : "Siap (fallback feature print). \(featurePrints.count) orang."
        }
    }

    private func loadPeopleCounts() {
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: facesDir, includingPropertiesForKeys: [.isDirectoryKey]) else { return }
        for e in entries {
            let isDir = (try? e.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory ?? false
            guard isDir else { continue }
            let name  = e.lastPathComponent
            let count = (try? FileManager.default.contentsOfDirectory(
                at: e, includingPropertiesForKeys: nil))?.count ?? 0
            if count > 0 { people[name] = count }
        }
    }

    private func loadEmbeddings() {
        guard let data    = try? Data(contentsOf: embeddingsURL),
              let decoded = try? JSONDecoder().decode([String: [[Float]]].self, from: data)
        else { return }
        embeddings = decoded.filter { !$0.value.isEmpty }
    }

    private func saveEmbeddings() {
        try? JSONEncoder().encode(embeddings).write(to: embeddingsURL)
    }

    /// Migration: compute FaceNet embeddings from previously saved aligned face crops.
    private func rebuildEmbeddingsFromPhotos() {
        statusLog = "Migrasi: menghitung embeddings dari foto tersimpan…"
        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            var rebuilt: [String: [[Float]]] = [:]
            let names = await MainActor.run { Array(self.people.keys) }
            for name in names {
                let dir = self.facesDir.appendingPathComponent(name)
                guard let files = try? FileManager.default.contentsOfDirectory(
                    at: dir, includingPropertiesForKeys: nil) else { continue }
                for file in files where file.pathExtension.lowercased() == "jpg" {
                    guard let img = NSImage(contentsOf: file)?
                            .cgImage(forProposedRect: nil, context: nil, hints: nil),
                          let v = self.embedder.embed(img) else { continue }
                    rebuilt[name, default: []].append(v)
                }
            }
            await MainActor.run {
                self.embeddings = rebuilt.filter { !$0.value.isEmpty }
                self.saveEmbeddings()
                self.statusLog = "Siap! \(self.embeddings.count) orang — FaceNet embeddings."
            }
        }
    }

    private func loadFeaturePrints() {
        guard let data    = try? Data(contentsOf: fpDataURL),
              let encoded = try? JSONDecoder().decode([String: [Data]].self, from: data)
        else { return }
        featurePrints = encoded.compactMapValues { arr in
            arr.compactMap {
                try? NSKeyedUnarchiver.unarchivedObject(
                    ofClass: VNFeaturePrintObservation.self, from: $0)
            }
        }.filter { !$0.value.isEmpty }
    }

    private func saveFeaturePrints() {
        let encoded = featurePrints.compactMapValues { prints in
            prints.compactMap {
                try? NSKeyedArchiver.archivedData(withRootObject: $0, requiringSecureCoding: true)
            }
        }
        try? JSONEncoder().encode(encoded).write(to: fpDataURL)
    }

    // MARK: - Enrollment

    func startEnroll(name: String) {
        let dir = facesDir.appendingPathComponent(name)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        enrollName     = name
        enrollProgress = 0
        frameSkip      = 0
        isEnrolling    = true
        if people[name] == nil { people[name] = 0 }
    }

    func cancelEnroll() {
        isEnrolling = false
        persistEnrollment()
    }

    func deletePerson(_ name: String) {
        try? FileManager.default.removeItem(at: facesDir.appendingPathComponent(name))
        people.removeValue(forKey: name)
        embeddings.removeValue(forKey: name)
        featurePrints.removeValue(forKey: name)
        saveEmbeddings()
        if !usesFaceNet { saveFeaturePrints() }
        statusLog = "\(name) dihapus. \(embeddings.count) orang tersisa."
    }

    private func persistEnrollment() {
        if usesFaceNet { saveEmbeddings() } else { saveFeaturePrints() }
        statusLog = "✅ \(enrollName) terdaftar — langsung bisa dikenali."
    }

    // MARK: - Frame Processing

    func processFrame(_ image: CGImage) {
        frameSkip += 1
        if isEnrolling {
            if !results.isEmpty { results = [] }   // don't leave frozen boxes during enroll
            guard frameSkip % 3 == 0, !enrollBusy else { return }
            enrollBusy = true
            let name = enrollName
            Task.detached { [weak self] in
                guard let self else { return }
                let sample = self.saveEnrollFrame(image, name: name)
                await MainActor.run {
                    self.enrollBusy = false
                    // Mutate the stores on main only (they're read by the UI/recognition)
                    switch sample {
                    case .embedding(let v)?:   self.embeddings[name, default: []].append(v)
                    case .featurePrint(let p)?: self.featurePrints[name, default: []].append(p)
                    case nil: return
                    }
                    guard self.isEnrolling else { return }
                    self.enrollProgress         += 1
                    self.people[self.enrollName] = (self.people[self.enrollName] ?? 0) + 1
                    if self.enrollProgress >= self.enrollTarget {
                        self.isEnrolling = false
                        self.persistEnrollment()
                    }
                }
            }
        } else {
            // Run even with nobody enrolled, so faces show as "Unknown" instead of
            // no boxes at all (or stale boxes after deleting the last person).
            guard !recogBusy else { return }
            recogBusy = true
            let embSnap = embeddings, fpSnap = featurePrints   // snapshot: no cross-thread access
            Task.detached { [weak self] in
                guard let self else { return }
                let found = self.recognizeFaces(in: image, embeddings: embSnap, featurePrints: fpSnap)
                await MainActor.run { self.results = found; self.recogBusy = false }
            }
        }
    }

    // MARK: - Private: enrollment frame

    private enum EnrollSample {
        case embedding([Float])
        case featurePrint(VNFeaturePrintObservation)
    }

    /// Runs off the main thread: computes the sample and saves the crop, but does not
    /// touch shared state — the caller appends the sample on the main thread.
    private func saveEnrollFrame(_ image: CGImage, name: String) -> EnrollSample? {
        guard let (aligned, obs) = detectAndAlign(image) else { return nil }

        // Skip tiny faces — they produce garbage embeddings
        guard obs.boundingBox.width * CGFloat(image.width) >= minFacePixels else { return nil }

        let sample: EnrollSample
        if embedder.isAvailable {
            guard let v = embedder.embed(aligned) else { return nil }
            sample = .embedding(v)
        } else {
            guard let fp = extractFeaturePrint(from: aligned) else { return nil }
            sample = .featurePrint(fp)
        }

        // Keep aligned crop on disk so embeddings can be rebuilt (e.g. after a model swap)
        let dir   = facesDir.appendingPathComponent(name)
        let count = (try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: nil))?.count ?? 0
        let dest  = dir.appendingPathComponent("img_\(count).jpg")
        let bmp   = NSBitmapImageRep(cgImage: aligned)
        if let data = bmp.representation(using: .jpeg,
                          properties: [.compressionFactor: NSNumber(value: 0.9)]) {
            try? data.write(to: dest)
        }
        return sample
    }

    // MARK: - Private: recognition

    private func recognizeFaces(in image: CGImage,
                                embeddings: [String: [[Float]]],
                                featurePrints: [String: [VNFeaturePrintObservation]]) -> [FaceResult] {
        let req = VNDetectFaceLandmarksRequest()
        try? VNImageRequestHandler(cgImage: image).perform([req])
        return (req.results ?? []).compactMap { obs in
            guard obs.boundingBox.width * CGFloat(image.width) >= minFacePixels,
                  let aligned = alignFace(image, obs) else {
                return FaceResult(name: "Unknown", boundingBox: obs.boundingBox, confidence: 0)
            }
            return embedder.isAvailable
                ? embeddingResult(aligned, obs: obs, embeddings: embeddings)
                : distanceResult(aligned, obs: obs, featurePrints: featurePrints)
        }
    }

    /// FaceNet path: max cosine similarity over each person's stored embeddings
    private func embeddingResult(_ face: CGImage, obs: VNFaceObservation,
                                 embeddings: [String: [[Float]]]) -> FaceResult? {
        guard let v = embedder.embed(face) else { return nil }
        var bestName: String? = nil
        var bestSim:  Float   = similarityThreshold

        for (name, vectors) in embeddings {
            for stored in vectors {
                let sim = cosineSimilarity(v, stored)
                if sim > bestSim { bestSim = sim; bestName = name }
            }
        }
        return FaceResult(name: bestName ?? "Unknown",
                          boundingBox: obs.boundingBox,
                          confidence: bestName != nil ? bestSim : 0)
    }

    /// Fallback path: VNFeaturePrintObservation.computeDistance
    private func distanceResult(_ face: CGImage, obs: VNFaceObservation,
                                featurePrints: [String: [VNFeaturePrintObservation]]) -> FaceResult? {
        guard let fp = extractFeaturePrint(from: face) else { return nil }
        var bestName: String? = nil
        var bestDist: Float   = 0.72   // threshold — lower = stricter

        for (name, prints) in featurePrints {
            for p in prints {
                var d: Float = 0
                try? fp.computeDistance(&d, to: p)
                if d < bestDist { bestDist = d; bestName = name }
            }
        }
        let confidence = bestName != nil ? (0.72 - bestDist) / 0.72 : 0
        return FaceResult(name: bestName ?? "Unknown", boundingBox: obs.boundingBox,
                          confidence: max(0, confidence))
    }

    // MARK: - Face detection + alignment

    /// Returns aligned face CGImage + the VNFaceObservation
    private func detectAndAlign(_ image: CGImage) -> (CGImage, VNFaceObservation)? {
        let req = VNDetectFaceLandmarksRequest()
        try? VNImageRequestHandler(cgImage: image).perform([req])
        guard let obs = req.results?.first,
              let aligned = alignFace(image, obs) else { return nil }
        return (aligned, obs)
    }

    /// Align face by rotating so eyes are horizontal — equivalent to what MTCNN does
    private func alignFace(_ image: CGImage, _ obs: VNFaceObservation) -> CGImage? {
        let w = CGFloat(image.width), h = CGFloat(image.height)
        let bb = obs.boundingBox   // Vision: bottom-left origin, normalized

        let ciImage = CIImage(cgImage: image)

        // Try to get eye positions from landmarks
        if let lm    = obs.landmarks,
           let leArr = (lm.leftPupil  ?? lm.leftEye)?.normalizedPoints,
           let reArr = (lm.rightPupil ?? lm.rightEye)?.normalizedPoints,
           !leArr.isEmpty, !reArr.isEmpty {

            let lc = avgPoint(leArr)
            let rc = avgPoint(reArr)

            // Convert landmark (bounding-box-normalized, Vision y=bottom) → CIImage pixels
            // CIImage also uses bottom-left origin, so no y-flip needed
            let lx = (bb.minX + lc.x * bb.width)  * w
            let ly = (bb.minY + lc.y * bb.height) * h
            let rx = (bb.minX + rc.x * bb.width)  * w
            let ry = (bb.minY + rc.y * bb.height) * h

            let mx      = (lx + rx) / 2
            let my      = (ly + ry) / 2
            let angle   = atan2(ry - ly, rx - lx)   // roll angle
            let eyeDist = hypot(rx - lx, ry - ly)
            let size    = eyeDist * 4.0

            // Rotate around eye midpoint
            let t = CGAffineTransform(translationX: mx, y: my)
                .rotated(by: -angle)
                .translatedBy(x: -mx, y: -my)

            let rotated  = ciImage.transformed(by: t)
            let cropRect = CGRect(x: mx - size * 0.5, y: my - size * 0.5,
                                  width: size, height: size)
            let cropped  = rotated.cropped(to: cropRect)

            if let cg = ciCtx.createCGImage(cropped, from: cropped.extent) {
                return resize(cg, to: 224)
            }
        }

        // Fallback: simple padded crop without rotation
        let rect = CGRect(x: bb.minX * w,        y: (1 - bb.maxY) * h,
                         width: bb.width * w, height: bb.height * h)
            .insetBy(dx: -bb.width * w * 0.2, dy: -bb.height * h * 0.2)
            .intersection(CGRect(x: 0, y: 0, width: w, height: h))
        guard let cropped = image.cropping(to: rect) else { return nil }
        return resize(cropped, to: 224)
    }

    // MARK: - Helpers

    private func extractFeaturePrint(from image: CGImage) -> VNFeaturePrintObservation? {
        let req = VNGenerateImageFeaturePrintRequest()
        try? VNImageRequestHandler(cgImage: image).perform([req])
        return req.results?.first as? VNFeaturePrintObservation
    }

    private func avgPoint(_ pts: [CGPoint]) -> CGPoint {
        let s = pts.reduce(.zero) { CGPoint(x: $0.x + $1.x, y: $0.y + $1.y) }
        return CGPoint(x: s.x / CGFloat(pts.count), y: s.y / CGFloat(pts.count))
    }

    private func resize(_ image: CGImage, to size: Int) -> CGImage? {
        let ctx = CGContext(data: nil, width: size, height: size,
                           bitsPerComponent: 8, bytesPerRow: 0,
                           space: CGColorSpaceCreateDeviceRGB(),
                           bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        ctx?.draw(image, in: CGRect(x: 0, y: 0,
                                    width: CGFloat(size), height: CGFloat(size)))
        return ctx?.makeImage()
    }
}

