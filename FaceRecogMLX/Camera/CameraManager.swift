import AVFoundation
import CoreImage
import Combine
import SwiftUI

// MARK: - Camera Manager

final class CameraManager: NSObject, ObservableObject {
    @Published var currentFrame: CGImage?

    let session  = AVCaptureSession()
    private let output    = AVCaptureVideoDataOutput()
    private let queue     = DispatchQueue(label: "camera.queue")
    private let ciContext = CIContext()

    func start() {
        // requestAccess is a no-op when already authorized (calls back immediately).
        // On first launch macOS shows the system permission dialog automatically.
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            guard granted else { return }
            self?.setupAndRun()
        }
    }

    private func setupAndRun() {
        queue.async { [weak self] in
            guard let self, !self.session.isRunning else { return }
            // Configure only once — re-adding the input after stop() fails and leaves a black preview.
            if self.session.inputs.isEmpty {
                guard self.configure() else { return }
            }
            self.session.startRunning()
        }
    }

    // Returns true if session was configured successfully.
    // defer { commitConfiguration() } fires when this function returns,
    // before the caller reaches startRunning().
    private func configure() -> Bool {
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        session.sessionPreset = .high
        guard
            let device = AVCaptureDevice.default(for: .video),
            let input  = try? AVCaptureDeviceInput(device: device),
            session.canAddInput(input)
        else { return false }
        session.addInput(input)
        output.setSampleBufferDelegate(self, queue: queue)
        output.alwaysDiscardsLateVideoFrames = true
        guard session.canAddOutput(output) else { return false }
        session.addOutput(output)
        return true
    }

    func stop() {
        queue.async { [weak self] in
            guard let self, self.session.isRunning else { return }
            self.session.stopRunning()
        }
    }
}

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let ci = CIImage(cvPixelBuffer: pb)
        guard let cg = ciContext.createCGImage(ci, from: ci.extent) else { return }
        DispatchQueue.main.async { [weak self] in self?.currentFrame = cg }
    }
}

// MARK: - Camera Preview

struct CameraPreview: NSViewRepresentable {
    let session: AVCaptureSession
    func makeNSView(context: Context) -> _PreviewNSView { _PreviewNSView(session: session) }
    func updateNSView(_ v: _PreviewNSView, context: Context) {}
}

class _PreviewNSView: NSView {
    private let previewLayer = AVCaptureVideoPreviewLayer()

    init(session: AVCaptureSession) {
        super.init(frame: .zero)
        previewLayer.session = session
        previewLayer.videoGravity = .resizeAspectFill
        wantsLayer = true
    }
    required init?(coder: NSCoder) { fatalError() }
    override func makeBackingLayer() -> CALayer { previewLayer }
    // Mirroring is done in SwiftUI (.scaleEffect) — AppKit can reset a backing layer's transform.

    override func layout() { super.layout(); previewLayer.frame = bounds }
}
