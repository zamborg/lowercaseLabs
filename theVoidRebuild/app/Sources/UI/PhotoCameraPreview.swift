import AVFoundation
import SwiftUI
import UIKit

/// Place one per camera inside the prototype's big and small circular masks.
struct PhotoCameraPreview: UIViewRepresentable {
    let layer: AVCaptureVideoPreviewLayer
    func makeUIView(context: Context) -> Host { Host(preview: layer) }
    func updateUIView(_ view: Host, context: Context) { }
    final class Host: UIView {
        let preview: AVCaptureVideoPreviewLayer
        init(preview: AVCaptureVideoPreviewLayer) {
            self.preview = preview
            super.init(frame: .zero)
            preview.videoGravity = .resizeAspectFill
            layer.addSublayer(preview)
        }
        required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }
        override func layoutSubviews() { super.layoutSubviews(); preview.frame = bounds }
    }
}
