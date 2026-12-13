import Accelerate
import CoreGraphics
import CoreImage
import Foundation
import Vision

guard (CommandLine.arguments.count == 3 || CommandLine.arguments.count == 4),
      let width = Int(CommandLine.arguments[1]),
      let height = Int(CommandLine.arguments[2]),
      width > 0, height > 0
else {
    fputs("Usage: foreground_matte <width> <height> [all]\n", stderr)
    exit(1)
}
let keepAllInstances = (CommandLine.arguments.count == 4 && CommandLine.arguments[3] == "all")

let frameBytes = width * height * 3
let outBytes = width * height
let stdinHandle = FileHandle.standardInput
let stdoutHandle = FileHandle.standardOutput

let rgbColorSpace = CGColorSpaceCreateDeviceRGB()
let grayColorSpace = CGColorSpaceCreateDeviceGray()
let ciContext = CIContext(options: [.useSoftwareRenderer: false])
let request = VNGenerateForegroundInstanceMaskRequest()

func readExact(_ count: Int) -> Data? {
    var buffer = Data()
    buffer.reserveCapacity(count)
    while buffer.count < count {
        let chunk = stdinHandle.readData(ofLength: count - buffer.count)
        if chunk.isEmpty {
            return nil
        }
        buffer.append(chunk)
    }
    return buffer
}

func selectCenterInstance(
    observation: VNInstanceMaskObservation,
    handler: VNImageRequestHandler,
    width: Int,
    height: Int
) -> IndexSet {
    let all = observation.allInstances
    if all.count <= 1 {
        return all
    }
    let roiX0 = Int(Double(width) * 0.35)
    let roiX1 = Int(Double(width) * 0.65)
    let roiY0 = Int(Double(height) * 0.45)
    let roiY1 = Int(Double(height) * 0.85)

    var bestIdx: Int?
    var bestScore = -1
    var probeMask = [UInt8](repeating: 0, count: width * height)
    let bounds = CGRect(x: 0, y: 0, width: width, height: height)

    for inst in all {
        let single = IndexSet(integer: inst)
        guard let pb = try? observation.generateScaledMaskForImage(forInstances: single, from: handler) else {
            continue
        }
        let ciMask = CIImage(cvPixelBuffer: pb)
        probeMask.withUnsafeMutableBytes { ptr in
            ciContext.render(
                ciMask,
                toBitmap: ptr.baseAddress!,
                rowBytes: width,
                bounds: bounds,
                format: .L8,
                colorSpace: grayColorSpace
            )
        }
        var score = 0
        for y in roiY0..<roiY1 {
            let rowOff = y * width
            for x in roiX0..<roiX1 where probeMask[rowOff + x] >= 128 {
                score += 1
            }
        }
        if score > bestScore {
            bestScore = score
            bestIdx = inst
        }
    }

    if let idx = bestIdx, bestScore > 0 {
        return IndexSet(integer: idx)
    }
    return all
}

var outMask = [UInt8](repeating: 0, count: outBytes)
let targetRect = CGRect(x: 0, y: 0, width: width, height: height)

while let rgbData = readExact(frameBytes) {
    autoreleasepool {
        guard let provider = CGDataProvider(data: rgbData as CFData),
              let cgImage = CGImage(
                  width: width,
                  height: height,
                  bitsPerComponent: 8,
                  bitsPerPixel: 24,
                  bytesPerRow: width * 3,
                  space: rgbColorSpace,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: false,
                  intent: .defaultIntent
              )
        else {
            fputs("Failed to construct CGImage\n", stderr)
            exit(2)
        }

        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
        do {
            try handler.perform([request])
        } catch {
            fputs("Vision error: \(error)\n", stderr)
            exit(3)
        }

        guard let obs = request.results?.first, !obs.allInstances.isEmpty else {
            _ = outMask.withUnsafeMutableBytes { ptr in
                memset(ptr.baseAddress!, 0, outBytes)
            }
            stdoutHandle.write(Data(outMask))
            return
        }

        let selected = keepAllInstances
            ? obs.allInstances
            : selectCenterInstance(observation: obs, handler: handler, width: width, height: height)
        guard let pb = try? obs.generateScaledMaskForImage(forInstances: selected, from: handler) else {
            _ = outMask.withUnsafeMutableBytes { ptr in
                memset(ptr.baseAddress!, 0, outBytes)
            }
            stdoutHandle.write(Data(outMask))
            return
        }

        let ciMask = CIImage(cvPixelBuffer: pb)
        outMask.withUnsafeMutableBytes { ptr in
            ciContext.render(
                ciMask,
                toBitmap: ptr.baseAddress!,
                rowBytes: width,
                bounds: targetRect,
                format: .L8,
                colorSpace: grayColorSpace
            )
        }
        stdoutHandle.write(Data(outMask))
    }
}
