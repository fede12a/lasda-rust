//! Prints `target_size(h, w, 16, budget)` for a few shapes, for comparison with transformers.
fn main() {
    for (h, w) in [(500usize, 500usize), (100, 300), (1200, 80), (17, 17), (3, 900), (333, 251), (64, 2000), (1, 1)] {
        let v: Vec<_> = [256usize, 384, 512].iter().map(|&m| hayai_ocr::preprocess::target_size(h, w, 16, m)).collect();
        println!("{h} {w} {v:?}");
    }
}
