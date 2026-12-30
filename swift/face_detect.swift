import CoreGraphics
import Foundation
import ImageIO
import Vision

let args = Array(CommandLine.arguments.dropFirst())
if args.isEmpty {
    fputs("Usage: face_detect <image_path> [image_path ...]\n", stderr)
    exit(1)
}

struct FaceBox: Codable {
    let box: [Double]
    let confidence: Double
}

struct ImageResult: Codable {
    let path: String
    let faces: [FaceBox]
    let error: String?
}

var results: [ImageResult] = []
results.reserveCapacity(args.count)

for path in args {
    autoreleasepool {
        let url = URL(fileURLWithPath: path)
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil)
        else {
            results.append(ImageResult(path: path, faces: [], error: "failed_to_load_image"))
            return
        }

        let request = VNDetectFaceRectanglesRequest()
        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
        do {
            try handler.perform([request])
            let obs = (request.results as? [VNFaceObservation]) ?? []
            var faces: [FaceBox] = []
            faces.reserveCapacity(obs.count)
            for face in obs {
                let bb = face.boundingBox
                let x0 = max(0.0, min(1.0, Double(bb.minX)))
                let x1 = max(0.0, min(1.0, Double(bb.maxX)))
                // Convert Vision bottom-left origin to top-left normalized coordinates
                let y0 = max(0.0, min(1.0, 1.0 - Double(bb.maxY)))
                let y1 = max(0.0, min(1.0, 1.0 - Double(bb.minY)))
                if x1 > x0 && y1 > y0 {
                    faces.append(FaceBox(
                        box: [
                            (x0 * 10000.0).rounded() / 10000.0,
                            (y0 * 10000.0).rounded() / 10000.0,
                            (x1 * 10000.0).rounded() / 10000.0,
                            (y1 * 10000.0).rounded() / 10000.0,
                        ],
                        confidence: (Double(face.confidence) * 1000.0).rounded() / 1000.0
                    ))
                }
            }
            faces.sort { a, b in
                let aa = (a.box[2] - a.box[0]) * (a.box[3] - a.box[1])
                let ab = (b.box[2] - b.box[0]) * (b.box[3] - b.box[1])
                return aa > ab
            }
            results.append(ImageResult(path: path, faces: faces, error: nil))
        } catch {
            results.append(ImageResult(path: path, faces: [], error: "\(error)"))
        }
    }
}

let encoder = JSONEncoder()
if let data = try? encoder.encode(results), let text = String(data: data, encoding: .utf8) {
    print(text)
} else {
    fputs("Failed to encode face detection JSON\n", stderr)
    exit(2)
}
