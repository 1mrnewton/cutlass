//! How a face asks its lines to be spaced, which is also where a line's
//! middle lies against its baseline.

use crate::{Directory, FontError, i16_at, u16_at};

/// The bit of `fsSelection` that says the `OS/2` table's own numbers are
/// the ones to space lines by.
const USE_TYPO_METRICS: u16 = 1 << 7;

/// How far a face's line reaches from its baseline, in font design units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LineMetrics {
    /// From the baseline up to the line's top.
    pub ascent: i32,
    /// From the baseline down to its foot: negative below the baseline.
    pub descent: i32,
    /// The room between one line and the next.
    pub gap: i32,
}

impl LineMetrics {
    /// The face's own, chosen among the tables that give them the way
    /// FreeType and most text engines do: the `OS/2` table's when it says
    /// so, else those of `hhea`, else whatever `OS/2` has.
    pub(crate) fn read(directory: &Directory<'_>) -> Result<Self, FontError> {
        let hhea = directory.table(b"hhea")?;
        // Three signed numbers in a row, in both tables.
        let three = |table: &[u8], at: usize| -> Option<Self> {
            Some(Self {
                ascent: i16_at(table, at).ok()?.into(),
                descent: i16_at(table, at + 2).ok()?.into(),
                gap: i16_at(table, at + 4).ok()?.into(),
            })
        };
        // A table that is absent or too short to say has no say.
        let os2 = directory.table(b"OS/2").unwrap_or(&[]);
        let typo = three(os2, 68);
        let chosen = u16_at(os2, 62).is_ok_and(|bits| bits & USE_TYPO_METRICS != 0);
        if let (true, Some(typo)) = (chosen, typo) {
            return Ok(typo);
        }
        let own = three(hhea, 4).ok_or(FontError::Truncated)?;
        if own.ascent != 0 || own.descent != 0 {
            return Ok(own);
        }
        if let Some(typo) = typo.filter(|typo| typo.ascent != 0 || typo.descent != 0) {
            return Ok(typo);
        }
        Ok(match (u16_at(os2, 74), u16_at(os2, 76)) {
            (Ok(up), Ok(down)) => Self {
                ascent: up.into(),
                descent: -i32::from(down),
                gap: own.gap,
            },
            _ => own,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::LineMetrics;

    const SAMPLE: &[u8] = include_bytes!("../fixtures/sample.ttf");

    /// The sample face with `hhea`'s three numbers, and an `OS/2` table of
    /// `selection`, three typographic numbers and two of Windows'.
    fn face(hhea: [i16; 3], os2: Option<(u16, [i16; 3], [u16; 2])>) -> Vec<u8> {
        let count = usize::from(u16::from_be_bytes([SAMPLE[4], SAMPLE[5]]));
        let word = |at: usize| {
            u32::from_be_bytes([SAMPLE[at], SAMPLE[at + 1], SAMPLE[at + 2], SAMPLE[at + 3]])
                as usize
        };
        let mut tables: Vec<([u8; 4], Vec<u8>)> = (0..count)
            .map(|slot| 12 + slot * 16)
            .map(|at| {
                let (start, length) = (word(at + 8), word(at + 12));
                let tag = [SAMPLE[at], SAMPLE[at + 1], SAMPLE[at + 2], SAMPLE[at + 3]];
                (tag, SAMPLE[start..start + length].to_vec())
            })
            .filter(|(tag, _)| tag != b"OS/2")
            .collect();
        for (tag, table) in &mut tables {
            if tag == b"hhea" {
                for (slot, value) in hhea.iter().enumerate() {
                    table[4 + slot * 2..6 + slot * 2].copy_from_slice(&value.to_be_bytes());
                }
            }
        }
        if let Some((selection, typo, windows)) = os2 {
            let mut table = vec![0_u8; 78];
            table[62..64].copy_from_slice(&selection.to_be_bytes());
            for (slot, value) in typo.iter().enumerate() {
                table[68 + slot * 2..70 + slot * 2].copy_from_slice(&value.to_be_bytes());
            }
            for (slot, value) in windows.iter().enumerate() {
                table[74 + slot * 2..76 + slot * 2].copy_from_slice(&value.to_be_bytes());
            }
            tables.push((*b"OS/2", table));
        }
        tables.sort_by_key(|table| table.0);
        let mut file = vec![0, 1, 0, 0];
        file.extend(u16::try_from(tables.len()).unwrap().to_be_bytes());
        file.extend([0; 6]);
        let mut at = 12 + tables.len() * 16;
        let mut body = Vec::new();
        for (tag, bytes) in &tables {
            file.extend(tag);
            file.extend([0; 4]);
            file.extend(u32::try_from(at).unwrap().to_be_bytes());
            file.extend(u32::try_from(bytes.len()).unwrap().to_be_bytes());
            body.extend(bytes);
            body.resize(body.len().next_multiple_of(4), 0);
            at += bytes.len().next_multiple_of(4);
        }
        file.extend(body);
        file
    }

    fn metrics(bytes: &[u8]) -> (i32, i32, i32) {
        let LineMetrics {
            ascent,
            descent,
            gap,
        } = crate::read(bytes).unwrap().line_metrics();
        (ascent, descent, gap)
    }

    #[test]
    fn a_line_is_spaced_by_the_table_the_face_names() {
        let typo = [700, -300, 90];
        let windows = [1000, 400];
        // With no OS/2 table, or one that does not ask for its own.
        assert_eq!(metrics(&face([800, -200, 10], None)), (800, -200, 10));
        let bold = 1 << 5;
        assert_eq!(
            metrics(&face([800, -200, 10], Some((bold, typo, windows)))),
            (800, -200, 10)
        );
        assert_eq!(
            metrics(&face([800, -200, 10], Some((1 << 7, typo, windows)))),
            (700, -300, 90)
        );
        // An hhea that says nothing.
        assert_eq!(
            metrics(&face([0, 0, 0], Some((0, typo, windows)))),
            (700, -300, 90)
        );
        assert_eq!(
            metrics(&face([0, 0, 0], Some((0, [0; 3], windows)))),
            (1000, -400, 0)
        );
        assert_eq!(metrics(&face([0, 0, 0], None)), (0, 0, 0));
    }
}
