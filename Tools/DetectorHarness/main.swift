//
//  main.swift
//  DetectorHarness
//
//  DifferenceDetector を macOS 上で検証するためのコマンドラインツール。
//  使い方: run.sh [画像ファイル]   （省略時は合成した間違い探し画像で正解と照合する）
//

import CoreGraphics
import Foundation
import ImageIO
import simd
import UniformTypeIdentifiers

struct Shape {
    enum Kind { case circle, rect }
    var kind: Kind
    var rect: CGRect
    var color: (CGFloat, CGFloat, CGFloat)
}

func drawPicture(_ ctx: CGContext, shapes: [Shape], size: CGSize, framed: Bool) {
    ctx.setFillColor(red: 0.95, green: 0.93, blue: 0.85, alpha: 1)
    ctx.fill(CGRect(origin: .zero, size: size))
    for s in shapes {
        ctx.setFillColor(red: s.color.0, green: s.color.1, blue: s.color.2, alpha: 1)
        ctx.setStrokeColor(red: 0.1, green: 0.1, blue: 0.1, alpha: 1)
        ctx.setLineWidth(3)
        switch s.kind {
        case .circle: ctx.fillEllipse(in: s.rect); ctx.strokeEllipse(in: s.rect)
        case .rect: ctx.fill(s.rect); ctx.stroke(s.rect)
        }
    }
    guard framed else { return }
    ctx.setStrokeColor(red: 0, green: 0, blue: 0, alpha: 1)
    ctx.setLineWidth(6)
    ctx.stroke(CGRect(origin: .zero, size: size).insetBy(dx: 3, dy: 3))
}

func makePictureImage(shapes: [Shape], size: CGSize, framed: Bool) -> CGImage {
    let ctx = CGContext(data: nil, width: Int(size.width), height: Int(size.height), bitsPerComponent: 8,
                        bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    // 左上原点で描く
    ctx.translateBy(x: 0, y: size.height); ctx.scaleBy(x: 1, y: -1)
    drawPicture(ctx, shapes: shapes, size: size, framed: framed)
    return ctx.makeImage()!
}

/// 2 枚の絵を並べた紙面を、照明ムラ・ノイズ・わずかな回転/拡大付きで生成する。
/// hard では枠なしの絵・周囲の文字風の模様・カメラを傾けたような遠近の歪みを加える。
struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {   // SplitMix64
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// 生成する紙面の種類
/// - framed   : 枠のある 2 枚の絵（素直な配置）
/// - hard     : 枠なしの絵・周囲の文字風の模様・回転と遠近の歪み
/// - adjacent : 枠なしの絵が細い隙間で隣り合う（ネットの画像のスクショなど）。下地は色付き
/// - photo    : 角丸の枠の絵を紙ごと撮影したもの（文字・回転・遠近の歪み）
/// - screenshot : 枠なしの絵が画像の端いっぱいまであり、細い白い隙間で隣り合う（ネットの画像そのもの）
enum Layout: String, CaseIterable { case framed, hard, adjacent, photo, screenshot }

/// - Returns: 画像, 絵 A 内の正解（元画像の座標）, 2 つの絵の正しい範囲（元画像の座標の四隅：左上・右上・右下・左下）
func makeSyntheticPuzzle(vertical: Bool, layout: Layout, seed: UInt64) -> (CGImage, [CGPoint], [[CGPoint]]) {

    let framed = layout == .framed || layout == .photo
    let distorted = layout == .hard || layout == .photo
    var rng = SeededGenerator(state: seed)
    let pic = CGSize(width: 600, height: 450)
    var shapes: [Shape] = []
    for _ in 0..<45 {
        let w = CGFloat.random(in: 20...110, using: &rng), h = CGFloat.random(in: 20...110, using: &rng)
        shapes.append(Shape(kind: Bool.random(using: &rng) ? .circle : .rect,
                            rect: CGRect(x: .random(in: 10...(pic.width - w - 10), using: &rng),
                                         y: .random(in: 10...(pic.height - h - 10), using: &rng),
                                         width: w, height: h),
                            color: (.random(in: 0...1, using: &rng), .random(in: 0...1, using: &rng),
                                    .random(in: 0...1, using: &rng))))
    }
    var modified = shapes
    var truth: [CGPoint] = []   // 絵 A 内の正解中心
    // 色替え
    for i in [38, 41] {   // 前面に近い図形（他に隠れにくい）
        modified[i].color = (1 - shapes[i].color.0, 1 - shapes[i].color.1, shapes[i].color.2)
        truth.append(CGPoint(x: shapes[i].rect.midX, y: shapes[i].rect.midY))
    }
    // 追加
    let added = Shape(kind: .circle, rect: CGRect(x: 420, y: 60, width: 40, height: 40), color: (0.1, 0.6, 0.2))
    modified.append(added); truth.append(CGPoint(x: added.rect.midX, y: added.rect.midY))
    // 消去（最前面の図形）
    let removed = modified.remove(at: 44)
    truth.append(CGPoint(x: removed.rect.midX, y: removed.rect.midY))
    // 小さな追加
    let small = Shape(kind: .rect, rect: CGRect(x: 100, y: 380, width: 22, height: 22), color: (0.9, 0.1, 0.9))
    modified.append(small); truth.append(CGPoint(x: small.rect.midX, y: small.rect.midY))

    // EDGE_GRASS=1：絵の下端に接した大きな差分（A だけにある草むら）
    if ProcessInfo.processInfo.environment["EDGE_GRASS"] != nil {
        let grass = Shape(kind: .rect, rect: CGRect(x: 180, y: pic.height - 45, width: 220, height: 45), color: (0.2, 0.65, 0.2))
        shapes.append(grass)
        truth.append(CGPoint(x: grass.rect.midX, y: grass.rect.midY))
    }
    let a = makePictureImage(shapes: shapes, size: pic, framed: framed)
    let b = makePictureImage(shapes: modified, size: pic, framed: framed)

    let page: CGSize
    switch layout {
    case .adjacent: page = vertical ? CGSize(width: 640, height: 960) : CGSize(width: 1260, height: 500)
    case .screenshot: page = vertical ? CGSize(width: pic.width, height: pic.height * 2 + 10)
                                      : CGSize(width: pic.width * 2 + 10, height: pic.height)
    default: page = vertical ? CGSize(width: 800, height: 1150) : CGSize(width: 1450, height: 700)
    }
    let ctx = CGContext(data: nil, width: Int(page.width), height: Int(page.height), bitsPerComponent: 8,
                        bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.translateBy(x: 0, y: page.height); ctx.scaleBy(x: 1, y: -1)
    if layout == .adjacent {
        ctx.setFillColor(red: 0.55, green: 0.75, blue: 0.95, alpha: 1)
    } else {
        ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
    }
    ctx.fill(CGRect(origin: .zero, size: page))
    if layout != .adjacent && layout != .screenshot {
        ctx.setFillColor(red: 0.2, green: 0.2, blue: 0.2, alpha: 1)
        ctx.fill(CGRect(x: 80, y: 20, width: 400, height: 30))   // タイトル風の帯
    }

    let originA: CGPoint, originB: CGPoint
    if layout == .screenshot {
        originA = .zero
        originB = vertical ? CGPoint(x: 0, y: pic.height + 10) : CGPoint(x: pic.width + 10, y: 0)
    } else if layout == .adjacent {
        originA = vertical ? CGPoint(x: 20, y: 25) : CGPoint(x: 25, y: 25)
        originB = vertical ? CGPoint(x: 20, y: 25 + pic.height + 8) : CGPoint(x: 25 + pic.width + 8, y: 25)
    } else {
        originA = vertical ? CGPoint(x: 100, y: 70) : CGPoint(x: 60, y: 120)
        originB = vertical ? CGPoint(x: 95, y: 620) : CGPoint(x: 760, y: 128)
    }
    let rotationB: CGFloat = layout == .adjacent || layout == .screenshot ? 0 : 0.6 * .pi / 180
    let scaleB: CGFloat = layout == .adjacent || layout == .screenshot ? 1 : 1.015
    func place(_ image: CGImage, at origin: CGPoint, rotation: CGFloat, scale: CGFloat) {
        ctx.saveGState()
        ctx.translateBy(x: origin.x + pic.width / 2, y: origin.y + pic.height / 2)
        ctx.rotate(by: rotation)
        ctx.scaleBy(x: scale, y: -scale)   // CGImage は下原点なので反転して描く
        ctx.draw(image, in: CGRect(x: -pic.width / 2, y: -pic.height / 2, width: pic.width, height: pic.height))
        ctx.restoreGState()
    }
    place(a, at: originA, rotation: 0, scale: 1)
    place(b, at: originB, rotation: rotationB, scale: scaleB)
    func corners(origin: CGPoint, rotation: CGFloat, scale: CGFloat) -> [CGPoint] {
        let c = cos(rotation), s = sin(rotation)
        let center = CGPoint(x: origin.x + pic.width / 2, y: origin.y + pic.height / 2)
        return [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map { sx, sy in
            let x = sx * pic.width / 2 * scale, y = sy * pic.height / 2 * scale
            return CGPoint(x: center.x + c * x - s * y, y: center.y + s * x + c * y)
        }
    }
    var regions = [corners(origin: originA, rotation: 0, scale: 1), corners(origin: originB, rotation: rotationB, scale: scaleB)]

    if layout == .hard || layout == .photo {
        // 絵の周囲に文字風の小さな模様（2 つの絵で共通しない）
        let pictures = [CGRect(origin: originA, size: pic), CGRect(origin: originB, size: pic)].map { $0.insetBy(dx: -6, dy: -6) }
        ctx.setFillColor(red: 0.15, green: 0.15, blue: 0.15, alpha: 1)
        var placed = 0
        while placed < 140 {
            let r = CGRect(x: .random(in: 0...(page.width - 20), using: &rng), y: .random(in: 0...(page.height - 14), using: &rng),
                           width: .random(in: 6...18, using: &rng), height: .random(in: 8...14, using: &rng))
            guard !pictures.contains(where: { $0.intersects(r) }) else { continue }
            ctx.fill(r)
            placed += 1
        }
    }

    // 照明ムラ（右下ほど暗い）
    let gradient = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
                              colors: [CGColor(red: 0, green: 0, blue: 0, alpha: 0),
                                       CGColor(red: 0, green: 0, blue: 0, alpha: 0.25)] as CFArray,
                              locations: [0, 1])!
    ctx.drawLinearGradient(gradient, start: .zero, end: CGPoint(x: page.width, y: page.height), options: [])

    var image = ctx.makeImage()!
    var points = truth.map { CGPoint(x: $0.x + originA.x, y: $0.y + originA.y) }
    if distorted {
        // 紙面全体に回転（3.5°）と射影変換（カメラの傾き）をかける
        let w = page.width, h = page.height
        let angle = 3.5 * Double.pi / 180, c = cos(angle), s = sin(angle)
        let rotation = simd_double3x3(rows: [SIMD3(c, -s, w / 2 - c * w / 2 + s * h / 2),
                                             SIMD3(s, c, h / 2 - s * w / 2 - c * h / 2), SIMD3(0, 0, 1)])
        let perspective = simd_double3x3(rows: [SIMD3(1.0, 0.04, 0), SIMD3(0.02, 1.0, 0),
                                                SIMD3(0.06 / w, 0.08 / h, 1)])
        let homography = perspective * rotation
        image = applyPerspective(image, homography: homography)
        func warp(_ p: CGPoint) -> CGPoint {
            let q = homography * SIMD3(Double(p.x), Double(p.y), 1)
            return CGPoint(x: q.x / q.z, y: q.y / q.z)
        }
        points = points.map(warp)
        regions = regions.map { $0.map(warp) }
    }
    image = addNoise(image)
    return (image, points, regions)
}

/// 出力座標 q = H·p となるように画像を射影変換する（逆写像 + 双線形補間）
func applyPerspective(_ image: CGImage, homography: simd_double3x3) -> CGImage {
    let w = image.width, h = image.height
    var src = [UInt8](repeating: 0, count: w * h * 4)
    let srcCtx = CGContext(data: &src, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                           space: CGColorSpace(name: CGColorSpace.sRGB)!,
                           bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    srcCtx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
    var dst = [UInt8](repeating: 255, count: w * h * 4)
    let inverse = homography.inverse
    for y in 0..<h {
        for x in 0..<w {
            let p = inverse * SIMD3(Double(x) + 0.5, Double(y) + 0.5, 1)
            let sx = p.x / p.z - 0.5, sy = p.y / p.z - 0.5
            guard sx >= 0, sy >= 0, sx < Double(w - 1), sy < Double(h - 1) else { continue }
            let x0 = Int(sx), y0 = Int(sy), fx = sx - Double(x0), fy = sy - Double(y0)
            for c in 0..<4 {
                func v(_ xx: Int, _ yy: Int) -> Double { Double(src[(yy * w + xx) * 4 + c]) }
                let top = v(x0, y0) * (1 - fx) + v(x0 + 1, y0) * fx
                let bottom = v(x0, y0 + 1) * (1 - fx) + v(x0 + 1, y0 + 1) * fx
                dst[(y * w + x) * 4 + c] = UInt8(clamping: Int((top * (1 - fy) + bottom * fy).rounded()))
            }
        }
    }
    let dstCtx = CGContext(data: &dst, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                           space: CGColorSpace(name: CGColorSpace.sRGB)!,
                           bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    return dstCtx.makeImage()!
}

func addNoise(_ image: CGImage) -> CGImage {
    let w = image.width, h = image.height
    var px = [UInt8](repeating: 0, count: w * h * 4)
    let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                        space: CGColorSpace(name: CGColorSpace.sRGB)!,
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
    var noiseRNG = SeededGenerator(state: 42)
    for i in 0..<(w * h * 4) where i % 4 != 3 {
        px[i] = UInt8(clamping: Int(px[i]) + Int.random(in: -12...12, using: &noiseRNG))
    }
    return ctx.makeImage()!
}

func loadImage(_ path: String) -> CGImage? {
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil) else { return nil }
    let opts: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                 kCGImageSourceCreateThumbnailWithTransform: true,
                                 kCGImageSourceThumbnailMaxPixelSize: 2048]
    return CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)
}

func savePNG(_ image: CGImage, _ path: String) {
    let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL,
                                               UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, image, nil)
    CGImageDestinationFinalize(dest)
}

let args = CommandLine.arguments
let outputDir = URL(fileURLWithPath: args[1])
let detector = try DifferenceDetector(metallibURL: outputDir.appendingPathComponent("default.metallib"))
var debugName = ""
detector.debugSink = { name, values, width, height in
    guard !debugName.isEmpty else { return }
    guard name == "difference" || name.hasPrefix("map_") else {
        print("   [\(name)] \(width)x\(height): " + values.map { String(format: "%.3f", $0) }.joined(separator: " "))
        return
    }
    let gain: Float = name == "difference" ? 2 : 1
    let bytes = values.map { UInt8(clamping: Int(min(1, $0 * gain) * 255)) }
    let provider = CGDataProvider(data: Data(bytes) as CFData)!
    let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: width,
                        space: CGColorSpaceCreateDeviceGray(), bitmapInfo: [], provider: provider, decode: nil,
                        shouldInterpolate: false, intent: .defaultIntent)!
    savePNG(image, outputDir.appendingPathComponent("\(debugName)_\(name).png").path)
}
let sensitivity = Float(ProcessInfo.processInfo.environment["SENSITIVITY"] ?? "") ?? 0.5

@discardableResult
/// - Returns: (正解のうち検出できた数, 誤検出数, 処理時間, 範囲の四隅のずれの最大値（絵の対角線に対する割合）)
func report(_ name: String, image: CGImage, truth: [CGPoint]?, truthRegions: [[CGPoint]]? = nil,
            verbose: Bool = true) throws -> (Int, Int, Double, Double) {
    debugName = verbose ? name : ""
    // QUAD_A / QUAD_B="x,y x,y x,y x,y"（左上・右上・右下・左下）でユーザーの範囲指定を再現する
    func quad(_ key: String) -> [CGPoint]? {
        guard let text = ProcessInfo.processInfo.environment[key] else { return nil }
        let points = text.split(separator: " ").compactMap { pair -> CGPoint? in
            let v = pair.split(separator: ",").compactMap { Double($0) }
            return v.count == 2 ? CGPoint(x: v[0], y: v[1]) : nil
        }
        return points.count == 4 ? points : nil
    }
    let manualQuads = quad("QUAD_A").flatMap { a in quad("QUAD_B").map { (a, $0) } }
    _ = try detector.detect(in: image, manualRegions: manualQuads)   // ウォームアップ
    var result = try detector.detect(in: image, options: DetectionOptions(sensitivity: sensitivity),
                                     manualRegions: manualQuads)
    if verbose {
        print("== \(name): \(image.width)x\(image.height)  \(String(format: "%.1f", result.elapsed * 1000)) ms")
        print(String(format: "   傾き %.2f°  絵のサイズ %dx%d", result.rotationDegrees,
                     result.alignedA.width, result.alignedA.height))
        print("   regionA=\(result.regionA.map { "(\(Int($0.x)),\(Int($0.y)))" })")
        print("   regionB=\(result.regionB.map { "(\(Int($0.x)),\(Int($0.y)))" })")
        for d in result.differences {
            print(String(format: "   diff #%d (%.0f,%.0f) 元画像A=(%.0f,%.0f) r=%.0f score=%.1f", d.id,
                         d.center.x, d.center.y, d.sourceCenterA.x, d.sourceCenterA.y, d.radius, d.score))
        }
    }
    // 自動で求めた範囲（傾き補正後の座標）を元画像の座標に戻して、正しい範囲と比べる
    var regionError = 0.0
    if let truthRegions {
        let angle = result.rotationDegrees * Double.pi / 180, c = cos(angle), s = sin(angle)
        let cx = Double(image.width) / 2, cy = Double(image.height) / 2
        func original(_ p: CGPoint) -> CGPoint {
            let x = Double(p.x) - cx, y = Double(p.y) - cy
            return CGPoint(x: c * x - s * y + cx, y: s * x + c * y + cy)
        }
        let found = [result.regionA.map(original), result.regionB.map(original)]
        var errors: [Double] = []
        for (f, t) in zip(found, truthRegions) {
            let diagonal = hypot(t[2].x - t[0].x, t[2].y - t[0].y)
            errors.append(zip(f, t).map { hypot($0.x - $1.x, $0.y - $1.y) }.max()! / diagonal)
        }
        regionError = errors.max()!
        if verbose {
            print(String(format: "   範囲のずれ A %.1f%%  B %.1f%%（四隅の最大、対角線比）", errors[0] * 100, errors[1] * 100))
            print("   正しい範囲A=\(truthRegions[0].map { "(\(Int($0.x)),\(Int($0.y)))" })")
            print("   検出範囲A  =\(found[0].map { "(\(Int($0.x)),\(Int($0.y)))" })")
        }
    }
    var hits = 0, falsePositives = 0
    let environment = ProcessInfo.processInfo.environment
    if environment["MANUAL"] != nil || environment["OVERLAY"] != nil {
        // 自動で求めた範囲を「ユーザーが指定した範囲」として渡し、手動モードを検証する。
        // OVERLAY="dx,dy,度,倍率" のときは、ユーザーが 2 枚を重ねる操作（そのずれ）も再現する
        let manual: DetectionResult
        let options = DetectionOptions(sensitivity: sensitivity)
        if let text = environment["OVERLAY"] {
            let v = text.split(separator: ",").compactMap { Double($0) }
            let dx = v.count > 0 ? v[0] : 0, dy = v.count > 1 ? v[1] : 0
            let degrees = v.count > 2 ? v[2] : 0, scale = v.count > 3 ? v[3] : 1
            let alignment = try detector.prepareAlignment(in: result.straightenedImage,
                                                          quadA: result.regionA, quadB: result.regionB)
            // 絵の中心まわりに回転・拡大してから平行移動（アプリの重ね合わせ画面と同じ）
            let cx = CGFloat(alignment.pictureA.width) / 2, cy = CGFloat(alignment.pictureA.height) / 2
            let overlay = CGAffineTransform(translationX: -cx, y: -cy)
                .concatenating(CGAffineTransform(scaleX: scale, y: scale))
                .concatenating(CGAffineTransform(rotationAngle: degrees * .pi / 180))
                .concatenating(CGAffineTransform(translationX: cx + dx, y: cy + dy))
            manual = try detector.detect(alignment: alignment, overlay: overlay, options: options)
        } else {
            manual = try detector.detect(in: result.straightenedImage, options: options,
                                         manualRegions: (result.regionA, result.regionB))
        }
        // 手動モードの座標は傾き補正後の画像上なので、元画像の座標に戻す
        let angle = result.rotationDegrees * Double.pi / 180, c = cos(angle), s = sin(angle)
        let cx = Double(image.width) / 2, cy = Double(image.height) / 2
        let differences = manual.differences.map { d -> PuzzleDifference in
            let x = Double(d.sourceCenterA.x) - cx, y = Double(d.sourceCenterA.y) - cy
            return PuzzleDifference(id: d.id, center: d.center, radius: d.radius,
                                    sourceCenterA: CGPoint(x: c * x - s * y + cx, y: s * x + c * y + cy), score: d.score)
        }
        result = DetectionResult(alignedA: manual.alignedA, alignedB: manual.alignedB,
                                 straightenedImage: manual.straightenedImage, rotationDegrees: manual.rotationDegrees,
                                 regionA: manual.regionA, regionB: manual.regionB, differences: differences,
                                 elapsed: manual.elapsed)
    }
    if let truth {
        // 円の中心が正解から 30px 以内、または円が正解点を含む（半径の 0.8 倍以内）なら一致
        func matches(_ d: PuzzleDifference, _ t: CGPoint) -> Bool {
            let distance = hypot(d.sourceCenterA.x - t.x, d.sourceCenterA.y - t.y)
            return distance < max(30, d.radius * 0.8)
        }
        hits = truth.filter { t in result.differences.contains { matches($0, t) } }.count
        falsePositives = result.differences.filter { d in !truth.contains { matches(d, $0) } }.count
        if verbose { print("   正解 \(hits)/\(truth.count) 検出, 誤検出 \(falsePositives)") }
        if ProcessInfo.processInfo.environment["EDGE_GRASS"] != nil, let grass = truth.last,
           !result.differences.contains(where: { matches($0, grass) }) {
            print("   \(name): 端の草を見逃し")
        }
    }
    if verbose, let answer = ResultRenderer.renderAnswer(result: result),
       let overview = ResultRenderer.renderOverview(result: result) {
        savePNG(answer,outputDir.appendingPathComponent("\(name)_result.png").path)
        savePNG(overview, outputDir.appendingPathComponent("\(name)_overview.png").path)
        savePNG(result.alignedA, outputDir.appendingPathComponent("\(name)_A.png").path)
        savePNG(result.alignedB, outputDir.appendingPathComponent("\(name)_B.png").path)
    }
    return (hits, falsePositives, result.elapsed, regionError)
}

if args.count > 2 {
    for path in args.dropFirst(2) {
        guard let image = loadImage(path) else { print("読み込めません: \(path)"); continue }
        try report(URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent, image: image, truth: nil)
    }
} else {
    let trials = Int(ProcessInfo.processInfo.environment["TRIALS"] ?? "") ?? 10
    let layouts = ProcessInfo.processInfo.environment["LAYOUT"].map { $0.split(separator: ",").compactMap { Layout(rawValue: String($0)) } }
        ?? Layout.allCases
    for layout in layouts {
      for vertical in [false, true] {
        let name = "\(layout.rawValue)_" + (vertical ? "vertical" : "horizontal")
        var hits = 0, total = 0, falsePositives = 0, failures = 0, elapsed = 0.0
        var regionErrors: [Double] = []
        let onlySeed = UInt64(ProcessInfo.processInfo.environment["SEED"] ?? "")
        for trial in 0..<trials {
            let seed = onlySeed ?? UInt64(trial + 1)
            let (image, truth, truthRegions) = makeSyntheticPuzzle(vertical: vertical, layout: layout, seed: seed)
            let verbose = onlySeed != nil
            if verbose { savePNG(image, outputDir.appendingPathComponent("\(name).png").path) }
            do {
                let r = try report(name, image: image, truth: truth, truthRegions: truthRegions, verbose: verbose)
                hits += r.0; falsePositives += r.1; elapsed += r.2
                regionErrors.append(r.3)
                if r.0 < truth.count || r.1 > 0 || r.3 > 0.03 {
                    print(String(format: "   seed %d: 正解 %d/%d 誤検出 %d 範囲のずれ %.1f%%", seed, r.0, truth.count, r.1, r.3 * 100))
                }
            } catch {
                failures += 1
                print("   seed \(seed): \(error.localizedDescription)")
            }
            total += truth.count
            if onlySeed != nil { break }
        }
        let meanRegion = regionErrors.reduce(0, +) / Double(max(1, regionErrors.count))
        print(String(format: "## %@: %d 試行  検出率 %d/%d  誤検出 %d  領域検出失敗 %d  範囲のずれ 平均 %.1f%% 最大 %.1f%%  平均 %.1f ms",
                     name, trials, hits, total, falsePositives, failures, meanRegion * 100,
                     (regionErrors.max() ?? 0) * 100, elapsed / Double(max(1, trials - failures)) * 1000))
      }
    }
}
