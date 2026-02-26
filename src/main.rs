use opencv::{
    core::{self, Rect, Vec3b, Vec4b},
    highgui, imgcodecs, imgproc, objdetect,
    prelude::*,
    videoio,
};

const WINDOWS_NAME: &str = "NekoCam";
const OVERLAY_IMG_PATH: &str = "nekomimi.png";

fn overlay_bgra_onto_bgr(
    frame: &mut Mat,
    overlay_bgra: &Mat,
    x: i32,
    y: i32,
) -> opencv::Result<()> {
    // frame: CV_8UC3 (BGR)
    // overlay_bgra: CV_8UC4 (BGRA)
    if frame.typ() != core::CV_8UC3 || overlay_bgra.typ() != core::CV_8UC4 {
        return Err(opencv::Error::new(
            core::StsBadArg,
            format!(
                "Unexpected Mat types. frame typ={}, overlay typ={}",
                frame.typ(),
                overlay_bgra.typ()
            ),
        ));
    }

    let fw = frame.cols();
    let fh = frame.rows();
    let ow = overlay_bgra.cols();
    let oh = overlay_bgra.rows();

    // 合成先ROIのクリップ（画面外にはみ出す場合に備える）
    let dst_x0 = x.max(0);
    let dst_y0 = y.max(0);
    let dst_x1 = (x + ow).min(fw);
    let dst_y1 = (y + oh).min(fh);

    if dst_x0 >= dst_x1 || dst_y0 >= dst_y1 {
        return Ok(()); // 全部画面外
    }

    // overlay側の開始位置（左/上がはみ出した分だけずらす）
    let src_x0 = dst_x0 - x;
    let src_y0 = dst_y0 - y;

    // ピクセル単位でアルファブレンド
    for dy in 0..(dst_y1 - dst_y0) {
        let fy = dst_y0 + dy;
        let sy = src_y0 + dy;

        for dx in 0..(dst_x1 - dst_x0) {
            let fx = dst_x0 + dx;
            let sx = src_x0 + dx;

            // overlay BGRA
            let o: Vec4b = *overlay_bgra.at_2d::<Vec4b>(sy, sx)?;
            let alpha = (o[3] as f32) / 255.0; // 0.0..1.0

            if alpha <= 0.0 {
                continue;
            }

            // frame BGR
            let f: Vec3b = *frame.at_2d::<Vec3b>(fy, fx)?;

            // out = overlay * a + frame * (1-a)
            let out_b = (o[0] as f32) * alpha + (f[0] as f32) * (1.0 - alpha);
            let out_g = (o[1] as f32) * alpha + (f[1] as f32) * (1.0 - alpha);
            let out_r = (o[2] as f32) * alpha + (f[2] as f32) * (1.0 - alpha);

            *frame.at_2d_mut::<Vec3b>(fy, fx)? = Vec3b::from([
                out_b.round().clamp(0.0, 255.0) as u8,
                out_g.round().clamp(0.0, 255.0) as u8,
                out_r.round().clamp(0.0, 255.0) as u8,
            ]);
        }
    }

    Ok(())
}

fn main() -> opencv::Result<()> {
    // WEBカメラ
    let mut cam = videoio::VideoCapture::new(0, videoio::CAP_ANY)?;
    if !videoio::VideoCapture::is_opened(&cam)? {
        return Err(opencv::Error::new(
            core::StsError,
            "Cannot open camera".to_string(),
        ));
    }

    // オーバーレイ画像を透過PNGとしてUNCHANGEDで読み込む（BGRAになる）
    let overlay_src = imgcodecs::imread(OVERLAY_IMG_PATH, imgcodecs::IMREAD_UNCHANGED)?;
    if overlay_src.empty() {
        return Err(opencv::Error::new(
            core::StsError,
            format!("Cannot read {}", OVERLAY_IMG_PATH),
        ));
    }
    if overlay_src.typ() != core::CV_8UC4 {
        return Err(opencv::Error::new(
            core::StsBadArg,
            format!(
                "{} must be 8-bit BGRA (CV_8UC4). typ={}",
                OVERLAY_IMG_PATH,
                overlay_src.typ()
            ),
        ));
    }

    // 顔検出器(正面)
    let mut face_cascade1 =
        objdetect::CascadeClassifier::new("haarcascade_frontalface_default.xml")?;
    // 顔検出器(側面)
    let mut face_cascade2 = objdetect::CascadeClassifier::new("haarcascade_profileface.xml")?;

    // ウィンドウを表示
    highgui::named_window(WINDOWS_NAME, highgui::WINDOW_AUTOSIZE)?;

    // メインループ
    loop {
        // フレームをキャプチャ
        let mut frame = Mat::default();
        cam.read(&mut frame)?;
        if frame.empty() {
            continue;
        }

        // キャプチャしたフレームをグレースケールに変換し
        // ヒストグラム均一化を適用する
        let mut gray = Mat::default();
        let mut eq = Mat::default();
        imgproc::cvt_color(
            &frame,
            &mut gray,
            imgproc::COLOR_BGR2GRAY,
            0,
            core::AlgorithmHint::ALGO_HINT_DEFAULT,
        )?;
        imgproc::equalize_hist(&gray, &mut eq)?;

        // まず正面で顔検出
        let mut faces = core::Vector::<Rect>::new();
        face_cascade1.detect_multi_scale(
            &eq,
            &mut faces,
            1.2,
            8,
            0,
            core::Size::new(60, 60),
            core::Size::default(),
        )?;
        if faces.len() == 0 {
            // 正面で検出できなかった場合は側面で顔検出
            face_cascade2.detect_multi_scale(
                &eq,
                &mut faces,
                1.2,
                8,
                0,
                core::Size::new(60, 60),
                core::Size::default(),
            )?;
        }

        // 検出された顔にオーバーレイ画像を重ねる
        for face in faces {
            // 顔サイズに合わせてオーバーレイ画像をリサイズ
            let mut overlay = Mat::default();
            imgproc::resize(
                &overlay_src,
                &mut overlay,
                face.size(),
                0.0,
                0.0,
                imgproc::INTER_LINEAR,
            )?;

            // 若干上にズラしてオーバーレイ画像を顔矩形に重ねる
            let offset_y = (face.height as f32 * 0.45) as i32;
            overlay_bgra_onto_bgr(&mut frame, &overlay, face.x, face.y - offset_y)?;
        }

        // フレームをウィンドウに表示する
        highgui::imshow(WINDOWS_NAME, &frame)?;

        // ESCキーで終了
        if highgui::wait_key(1)? == 27 {
            break;
        }

        // バツボタンで終了
        if highgui::get_window_property(WINDOWS_NAME, highgui::WND_PROP_VISIBLE)? < 1.0 {
            break;
        }
    }

    Ok(())
}
