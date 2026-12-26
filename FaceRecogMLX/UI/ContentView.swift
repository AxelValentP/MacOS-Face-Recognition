import SwiftUI
import Combine

struct ContentView: View {
    @StateObject private var camera = CameraManager()
    @StateObject private var engine = FaceEngine()
    @State private var enrollName = ""

    var body: some View {
        HStack(spacing: 0) {
            sidebar.frame(width: 260)
            Divider()
            cameraView
        }
        .frame(minWidth: 820, minHeight: 540)
        .onAppear  { engine.loadState(); camera.start() }
        .onDisappear { camera.stop() }
        .onReceive(
            camera.$currentFrame
                .compactMap { $0 }
                .throttle(for: .milliseconds(100), scheduler: RunLoop.main, latest: true)
        ) { engine.processFrame($0) }
    }

    // MARK: - Sidebar

    private var sidebar: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                Text("Face Recognition")
                    .font(.title3.bold())
                    .padding()
                Divider()
                enrollSection.padding()
                Divider()
                modelSection.padding()
                Divider()
                peopleList
            }
        }
    }

    // MARK: Enroll

    private var enrollSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Daftarkan Wajah", systemImage: "person.badge.plus")
                .font(.headline)

            TextField("Nama...", text: $enrollName)
                .textFieldStyle(.roundedBorder)
                .disabled(engine.isEnrolling)

            if engine.isEnrolling {
                ProgressView(value: Double(engine.enrollProgress),
                             total: Double(engine.enrollTarget))
                    .tint(.cyan)
                HStack {
                    Text("Capturing \(engine.enrollProgress)/\(engine.enrollTarget)")
                        .font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button("Batal", role: .cancel) { engine.cancelEnroll() }
                        .controlSize(.small)
                }
            } else {
                Button {
                    engine.startEnroll(name: enrollName.trimmingCharacters(in: .whitespaces))
                    enrollName = ""
                } label: {
                    Label("Mulai Enroll", systemImage: "camera")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent).tint(.cyan)
                .disabled(enrollName.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
    }

    // MARK: Model status

    private var modelSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Model", systemImage: "brain")
                    .font(.headline)
                Spacer()
                if engine.usesFaceNet {
                    Label("FaceNet", systemImage: "checkmark.circle.fill")
                        .font(.caption2).foregroundStyle(.green)
                } else {
                    Label("scenePrint", systemImage: "exclamationmark.circle")
                        .font(.caption2).foregroundStyle(.orange)
                }
            }

            Text(engine.statusLog)
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            Text("Tanpa training — enroll langsung dikenali (cosine similarity).")
                .font(.caption2).foregroundStyle(.secondary)
        }
    }

    // MARK: People List

    private var peopleList: some View {
        VStack(alignment: .leading, spacing: 0) {
            Label("Terdaftar (\(engine.people.count))", systemImage: "person.2")
                .font(.headline)
                .padding([.horizontal, .top])
                .padding(.bottom, 6)

            if engine.people.isEmpty {
                Text("Belum ada wajah terdaftar.")
                    .font(.caption).foregroundStyle(.secondary)
                    .padding(.horizontal)
            } else {
                ForEach(engine.people.sorted(by: { $0.key < $1.key }), id: \.key) { name, count in
                    HStack {
                        Image(systemName: "person.fill").foregroundStyle(.cyan)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(name).font(.system(size: 13, weight: .medium))
                            Text("\(count) foto").font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Button {
                            engine.deletePerson(name)
                        } label: {
                            Image(systemName: "trash").foregroundStyle(.red.opacity(0.7))
                        }
                        .buttonStyle(.plain).help("Hapus \(name)")
                    }
                    .padding(.horizontal)
                    .padding(.vertical, 5)
                }
            }
        }
        .padding(.bottom, 12)
    }

    // MARK: - Camera View

    private var cameraView: some View {
        GeometryReader { geo in
            ZStack {
                Color.black
                // Mirror the preview like a selfie camera. Only the video is flipped;
                // FaceBox mirrors its own x math so the labels stay readable.
                CameraPreview(session: camera.session)
                    .scaleEffect(x: -1, y: 1)
                if let frame = camera.currentFrame {
                    let imgSize = CGSize(width: frame.width, height: frame.height)
                    ForEach(engine.results.indices, id: \.self) { i in
                        FaceBox(result: engine.results[i], viewSize: geo.size, imageSize: imgSize)
                    }
                }
            }
        }
        .clipped()   // aspect-fill overflow / boxes must not draw over the sidebar
    }
}

// MARK: - Face Bounding Box

struct FaceBox: View {
    let result:    FaceResult
    let viewSize:  CGSize
    let imageSize: CGSize

    /// Maps a Vision box (normalized, bottom-left origin, un-mirrored camera frame)
    /// into view space, matching the preview's .resizeAspectFill + horizontal mirror.
    private var rect: CGRect {
        let bb    = result.boundingBox
        let scale = max(viewSize.width / imageSize.width, viewSize.height / imageSize.height)
        let dispW = imageSize.width  * scale
        let dispH = imageSize.height * scale
        let offX  = (viewSize.width  - dispW) / 2
        let offY  = (viewSize.height - dispH) / 2
        return CGRect(x: offX + (1 - bb.maxX) * dispW,
                      y: offY + (1 - bb.maxY) * dispH,
                      width: bb.width * dispW, height: bb.height * dispH)
    }

    var body: some View {
        let known = result.name != "Unknown" && result.name != "Perlu Training"
        let color: Color = known ? .cyan : .red
        ZStack(alignment: .topLeading) {
            Rectangle()
                .stroke(color, lineWidth: 2)
                .frame(width: rect.width, height: rect.height)
            HStack(spacing: 4) {
                Text(result.name)
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                if known {
                    Text("\(Int(result.confidence * 100))%")
                        .font(.system(size: 11, design: .monospaced))
                        .opacity(0.85)
                }
            }
            .foregroundStyle(.white)
            .padding(.horizontal, 6).padding(.vertical, 2)
            .background(color.opacity(0.75))
            .clipShape(Capsule())
            .offset(y: -22)
        }
        .position(x: rect.midX, y: rect.midY)
    }
}
