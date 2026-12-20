use image::{DynamicImage, ImageReader, ImageResult};
use std::{fs::File, io::BufReader, path::Path};

fn reader(path: &Path) -> ImageResult<ImageReader<BufReader<File>>> {
    // Downloaded pages can have a .jpg extension while containing WebP or PNG data.
    Ok(ImageReader::open(path)?.with_guessed_format()?)
}

pub fn open(path: impl AsRef<Path>) -> ImageResult<DynamicImage> {
    reader(path.as_ref())?.decode()
}

pub fn dimensions(path: &Path) -> ImageResult<(u32, u32)> {
    reader(path)?.into_dimensions()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_and_decodes_a_webp_named_jpg() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("10.jpg");
        let pixels = image::RgbImage::from_pixel(19, 13, image::Rgb([23, 78, 111]));
        pixels.save_with_format(&path, image::ImageFormat::WebP).unwrap();

        let (pages, error) = crate::App::scan_images(vec![path.clone()]).unwrap();
        assert!(error.is_none());
        assert_eq!((pages[0].width, pages[0].height), pixels.dimensions());
        assert_eq!(open(path).unwrap().into_rgb8(), pixels);
    }

    #[test]
    fn corrupt_jpeg_still_reports_a_decode_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("broken.jpg");
        std::fs::write(&path, [0xff, 0xd8, 0xff]).unwrap();
        assert!(dimensions(&path).is_err());
        assert!(open(path).is_err());
    }
}
