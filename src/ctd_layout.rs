use crate::detector::BoxDetection;
use image::GrayImage;

const INK: u8 = 100;

/// CTD's text mask ignores balloon outlines and panel art. In Japanese crops,
/// normal column spacing must not be treated as separate horizontal dialogue.
pub fn split(mask: &GrayImage, detection: &BoxDetection) -> Option<[BoxDetection; 2]> {
    let [x1, y1, x2, y2] = detection.xyxy;
    let left = (x1.floor() as u32).min(mask.width());
    let top = (y1.floor() as u32).min(mask.height());
    let right = (x2.ceil() as u32).min(mask.width());
    let bottom = (y2.ceil() as u32).min(mask.height());
    let width = right.saturating_sub(left);
    let height = bottom.saturating_sub(top);
    let short = width.min(height);
    if short < 45 {
        return None;
    }

    let mut columns = vec![0; width as usize];
    let mut rows = vec![0; height as usize];
    for y in top..bottom {
        for x in left..right {
            if mask.get_pixel(x, y)[0] >= INK {
                columns[(x - left) as usize] += 1;
                rows[(y - top) as usize] += 1;
            }
        }
    }
    let min_ink = (rows.iter().sum::<u32>() * 13 / 100).max(30);
    let mut best = None;
    let mut best_score = 0;
    for (vertical_cut, projection, across) in [(true, columns, height), (false, rows, width)] {
        let length = projection.len() as u32;
        let quiet = |ink: u32| ink <= (across / 80).max(1);
        let mut end = 0;
        for run in projection.chunk_by(|a, b| quiet(*a) == quiet(*b)) {
            let start = end;
            let gap = run.len() as u32;
            end += gap;
            if !quiet(run[0])
                || gap < (short / 15).max(6)
                || start < length / 8
                || length - end < length / 8
            {
                continue;
            }
            let (first_area, second_area) = if vertical_cut {
                (
                    [left, top, left + start, bottom],
                    [left + end, top, right, bottom],
                )
            } else {
                (
                    [left, top, right, top + start],
                    [left, top + end, right, bottom],
                )
            };
            let Some(first) = text_bounds(mask, first_area, min_ink) else {
                continue;
            };
            let Some(second) = text_bounds(mask, second_area, min_ink) else {
                continue;
            };
            let separated = if vertical_cut {
                // A stagger on both ends is evidence of independent columns.
                // In narrow portrait boxes, a wide-looking gutter is often
                // simply spacing between two lines of the same balloon.
                let staggered =
                    first[1] >= second[1] + height / 6 && first[3] >= second[3] + height / 6;
                let wide_gap = if width >= height {
                    short / 6
                } else {
                    short / 4
                };
                gap >= wide_gap.max(12) || staggered
            } else {
                let staggered =
                    first[0] >= second[0] + width / 5 && first[2] >= second[2] + width / 5;
                gap >= (short / 9).max(12) || (staggered && gap >= (short / 12).max(12))
            };
            let score = gap * if vertical_cut { 4 } else { 5 };
            if separated && score > best_score {
                best_score = score;
                best = Some(if vertical_cut {
                    [second, first]
                } else {
                    [first, second]
                });
            }
        }
    }

    let margin = (short / 40).clamp(2, 8);
    best.map(|parts| {
        parts.map(|[l, t, r, b]| BoxDetection {
            xyxy: [
                l.saturating_sub(margin).max(left) as f32,
                t.saturating_sub(margin).max(top) as f32,
                (r + margin).min(right) as f32,
                (b + margin).min(bottom) as f32,
            ],
            ..detection.clone()
        })
    })
}

fn text_bounds(
    mask: &GrayImage,
    [left, top, right, bottom]: [u32; 4],
    min_ink: u32,
) -> Option<[u32; 4]> {
    let (mut l, mut t, mut r, mut b) = (right, bottom, left, top);
    let mut ink = 0;
    for y in top..bottom {
        for x in left..right {
            if mask.get_pixel(x, y)[0] >= INK {
                l = l.min(x);
                t = t.min(y);
                r = r.max(x + 1);
                b = b.max(y + 1);
                ink += 1;
            }
        }
    }
    (ink >= min_ink && r.saturating_sub(l) >= 8 && b.saturating_sub(t) >= 8).then_some([l, t, r, b])
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn layout(width: u32, height: u32, columns: &[(u32, u32, u32)]) -> Option<[BoxDetection; 2]> {
        let mask = GrayImage::from_fn(width, height, |x, y| {
            let ink = columns.iter().any(|&(left, top, bottom)| {
                (left..left + 19).contains(&x) && (top..bottom).contains(&y) && (y - top) % 26 < 19
            });
            Luma([if ink { 255 } else { 0 }])
        });
        split(
            &mask,
            &BoxDetection {
                xyxy: [0., 0., width as f32, height as f32],
                score: 0.9,
                class: 1,
            },
        )
    }

    #[test]
    fn vertical_columns_inside_one_balloon_keep_their_full_box() {
        assert!(
            layout(
                170,
                133,
                &[
                    (5, 2, 110),
                    (37, 2, 95),
                    (69, 2, 125),
                    (102, 2, 48),
                    (137, 2, 78)
                ]
            )
            .is_none()
        );
        assert!(layout(99, 207, &[(8, 2, 199), (47, 4, 124)]).is_none());
    }

    #[test]
    fn staggered_and_stacked_dialogue_get_separate_regions() {
        let [right, left] = layout(
            200,
            196,
            &[
                (4, 74, 145),
                (35, 74, 190),
                (66, 74, 190),
                (103, 2, 145),
                (137, 2, 90),
                (172, 2, 77),
            ],
        )
        .unwrap();
        assert!(right.xyxy[0] > left.xyxy[2] && right.xyxy[1] < left.xyxy[1]);
        let [upper, lower] = layout(
            125,
            355,
            &[
                (27, 2, 114),
                (60, 2, 158),
                (91, 2, 76),
                (4, 201, 333),
                (35, 201, 349),
                (69, 201, 351),
            ],
        )
        .unwrap();
        assert!(upper.xyxy[3] < lower.xyxy[1]);
    }
}
