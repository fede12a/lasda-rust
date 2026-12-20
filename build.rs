use image::codecs::ico::{IcoEncoder, IcoFrame};
use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=assets/tamt.png");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let logo = image::open("assets/tamt.png")
        .expect("invalid logo")
        .into_rgba8();
    let mut canvas =
        image::RgbaImage::from_pixel(logo.width(), logo.height(), image::Rgba([255; 4]));
    image::imageops::overlay(&mut canvas, &logo, 0, 0);
    let icon = image::DynamicImage::ImageRgba8(canvas);
    icon.thumbnail(256, 256)
        .save(out.join("lasda.png"))
        .unwrap();

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let frames: Vec<_> = [16, 24, 32, 48, 64, 128, 256]
            .into_iter()
            .map(|size| {
                let frame = icon.thumbnail(size, size).into_rgba8();
                IcoFrame::as_png(
                    &frame,
                    frame.width(),
                    frame.height(),
                    image::ExtendedColorType::Rgba8,
                )
                .unwrap()
            })
            .collect();
        let path = out.join("lasda.ico");
        IcoEncoder::new(fs::File::create(&path).unwrap())
            .encode_images(&frames)
            .unwrap();
        let rc = out.join("lasda.rc");
        fs::write(
            &rc,
            format!(
                "1 ICON \"{}\"\n",
                path.display().to_string().replace('\\', "/")
            ),
        )
        .unwrap();
        embed_resource::compile(&rc, embed_resource::NONE)
            .manifest_required()
            .expect("could not embed the Lasda executable icon");
    }
}
