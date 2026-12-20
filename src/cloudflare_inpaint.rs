use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{
    DynamicImage, GrayImage, ImageFormat, RgbImage,
    imageops::{FilterType, crop_imm, resize},
};
use reqwest::blocking::{
    Client,
    multipart::{Form, Part},
};
use serde_json::Value;
use std::{
    io::{Cursor, Read},
    time::Duration,
};
use zeroize::Zeroizing;

pub const ENABLED: &str = "Cloudflare Reconstruction Enabled";
pub const ACCOUNT: &str = "Cloudflare Account ID";
pub const TOKEN: &str = "Cloudflare Workers AI Token";
const MODEL: &str = "@cf/black-forest-labs/flux-2-klein-4b";
const MAX_EDGE: u32 = 480;
const MAX_RESPONSE: u64 = 4 * 1024 * 1024;

pub struct CloudflareInpainter {
    client: Client,
    endpoint: String,
    token: Zeroizing<String>,
    limited: bool,
}

impl CloudflareInpainter {
    pub fn new(account: &str) -> Result<Self> {
        let account = account.trim();
        ensure!(
            account.len() == 32 && account.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "Enter the Cloudflare Account ID in the profile."
        );
        let token = crate::credentials::CloudflareToken::load()?
            .context("Save a Cloudflare Workers AI token before enabling reconstruction.")?;
        let client = Client::builder()
            .https_only(true)
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(120))
            .build()?;
        Ok(Self {
            client,
            endpoint: format!(
                "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{MODEL}"
            ),
            token,
            limited: false,
        })
    }

    pub fn is_limited(&self) -> bool {
        self.limited
    }

    pub fn fill(&mut self, image: &RgbImage, mask: &GrayImage) -> Result<Option<RgbImage>> {
        if self.limited {
            return Ok(None);
        }
        let (width, height) = image.dimensions();
        ensure!(
            image.dimensions() == mask.dimensions() && width > 0 && height > 0,
            "Invalid reconstruction crop"
        );
        let edge = width.max(height);
        let scale =
            |n| (u64::from(n) * u64::from(edge.min(MAX_EDGE)) / u64::from(edge)).max(1) as u32;
        let (w, h) = (scale(width), scale(height));
        let source = resize(image, w, h, FilterType::Triangle);
        let align = |n: u32| (n.div_ceil(32) * 32).max(256);
        let (cw, ch) = (align(w), align(h));
        let mut holes = GrayImage::new(cw, ch);
        for (x, y, px) in mask.enumerate_pixels() {
            if px[0] > 0 {
                holes.put_pixel(
                    (u64::from(x) * u64::from(w) / u64::from(width)) as u32,
                    (u64::from(y) * u64::from(h) / u64::from(height)) as u32,
                    image::Luma([255]),
                );
            }
        }
        // Neutralize masked ink before filling and keep a clear context border.
        let canvas = RgbImage::from_fn(cw, ch, |x, y| {
            if holes.get_pixel(x, y)[0] > 0 {
                image::Rgb([255; 3])
            } else {
                *source.get_pixel(x.min(w - 1), y.min(h - 1))
            }
        });
        let form = Form::new()
            .text("prompt", "Edit image 0 using image 1 as a location guide. Reconstruct the missing artwork at the white marks of image 1. Match the visible linework, colors and screentones of image 0, with no lettering. Keep the same framing and placement.")
            .text("width", cw.to_string())
            .text("height", ch.to_string())
            .part("input_image_0", png_part(canvas.into(), "crop.png")?)
            .part("input_image_1", png_part(holes.into(), "guide.png")?);
        let response = self
            .client
            .post(&self.endpoint)
            .bearer_auth(self.token.as_str())
            .multipart(form)
            .send()
            .map_err(|_| anyhow::anyhow!("Could not reach Cloudflare Workers AI"))?;
        if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
            self.limited = true;
            crate::log::warn(
                "Cloudflare returned HTTP 429; remaining regions use local cleaning for this batch.",
            );
            return Ok(None);
        }
        ensure!(
            response.status().is_success(),
            "Cloudflare Workers AI returned HTTP {}",
            response.status()
        );
        let reply: Value = serde_json::from_slice(&bounded(response, MAX_RESPONSE)?)
            .context("Invalid Cloudflare response")?;
        let bytes = output_bytes(&reply)?;
        let mut decoder = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_EDGE);
        limits.max_image_height = Some(MAX_EDGE);
        limits.max_alloc = Some(24 * 1024 * 1024);
        decoder.limits(limits);
        let filled = decoder
            .decode()
            .context("Invalid image returned by Cloudflare")?
            .into_rgb8();
        ensure!(
            filled.dimensions() == (cw, ch),
            "Cloudflare returned a different crop size"
        );
        Ok(Some(resize(
            &crop_imm(&filled, 0, 0, w, h).to_image(),
            width,
            height,
            FilterType::Triangle,
        )))
    }
}

fn png_part(image: DynamicImage, name: &str) -> Result<Part> {
    let mut output = Cursor::new(Vec::new());
    image.write_to(&mut output, ImageFormat::Png)?;
    Ok(Part::bytes(output.into_inner())
        .file_name(name.to_owned())
        .mime_str("image/png")?)
}

fn bounded(reader: impl Read, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| anyhow::anyhow!("Could not read Cloudflare's response"))?;
    ensure!(
        bytes.len() as u64 <= limit,
        "Cloudflare response exceeds the size limit"
    );
    Ok(bytes)
}

fn output_bytes(reply: &Value) -> Result<Vec<u8>> {
    ensure!(
        reply["success"] != false,
        "Cloudflare rejected the reconstruction request"
    );
    let data = reply["result"]["image"]
        .as_str()
        .or_else(|| reply["image"].as_str())
        .context("Cloudflare did not return an image")?;
    STANDARD
        .decode(data)
        .map_err(|_| anyhow::anyhow!("Cloudflare returned invalid image data"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn cloudflare_reads_first_party_image_responses() {
        let data = "AAEC";
        assert_eq!(
            output_bytes(&json!({"success":true,"result":{"image":data}})).unwrap(),
            [0, 1, 2]
        );
        assert_eq!(output_bytes(&json!({"image":data})).unwrap(), [0, 1, 2]);
        assert!(output_bytes(&json!({"success":false,"result":{"image":data}})).is_err());
        assert!(
            output_bytes(&json!({"result":{"image":"https://example.com/image.png"}})).is_err()
        );
    }
}
