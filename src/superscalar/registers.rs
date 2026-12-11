#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterInfo {
    pub latency: usize,
    pub last_op_group: i32,
    pub last_op_param: i64,
}

impl Default for RegisterInfo {
    fn default() -> Self {
        Self {
            latency: 0,
            last_op_group: -1,
            last_op_param: -1,
        }
    }
}

pub const REGISTER_COUNT: usize = 8;
pub const REGISTER_NEEDS_DISPLACEMENT: usize = 5;

pub const GROUP_ADD_RS: i32 = 2;
pub const GROUP_MUL_R: i32 = 3;

pub fn available_sources(registers: &[RegisterInfo; REGISTER_COUNT], cycle: usize) -> Vec<usize> {
    (0..REGISTER_COUNT)
        .filter(|&i| registers[i].latency <= cycle)
        .collect()
}

pub fn available_destinations(
    registers: &[RegisterInfo; REGISTER_COUNT],
    cycle: usize,
    source: Option<usize>,
    can_reuse: bool,
    allow_chained_mul: bool,
    op_group: i32,
    op_param: i64,
    is_add_rs: bool,
) -> Vec<usize> {
    (0..REGISTER_COUNT)
        .filter(|&i| {
            let reg = &registers[i];

            reg.latency <= cycle
                && (can_reuse || source != Some(i))
                && (allow_chained_mul
                    || op_group != GROUP_MUL_R
                    || reg.last_op_group != GROUP_MUL_R)
                && (reg.last_op_group != op_group || reg.last_op_param != op_param)
                && (!is_add_rs || i != REGISTER_NEEDS_DISPLACEMENT)
        })
        .collect()
}

/// Equivalente a selectRegister de RandomX.
/// Consume un u32 únicamente si hay más de un candidato.
pub fn select_register<F>(available: &[usize], mut next_u32: F) -> Option<usize>
where
    F: FnMut() -> u32,
{
    match available.len() {
        0 => None,
        1 => Some(available[0]),
        n => Some(available[(next_u32() as usize) % n]),
    }
}

pub fn forced_add_rs_source(available: &[usize], is_add_rs: bool) -> Option<usize> {
    if is_add_rs && available.len() == 2 && available.contains(&REGISTER_NEEDS_DISPLACEMENT) {
        Some(REGISTER_NEEDS_DISPLACEMENT)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initially_all_registers_are_available() {
        let regs = [RegisterInfo::default(); 8];

        assert_eq!(available_sources(&regs, 0), vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn latency_blocks_registers() {
        let mut regs = [RegisterInfo::default(); 8];
        regs[3].latency = 10;

        assert!(!available_sources(&regs, 9).contains(&3));
        assert!(available_sources(&regs, 10).contains(&3));
    }

    #[test]
    fn destination_cannot_equal_source() {
        let regs = [RegisterInfo::default(); 8];

        let available = available_destinations(&regs, 0, Some(2), false, false, 0, 2, false);

        assert!(!available.contains(&2));
    }

    #[test]
    fn add_rs_cannot_target_r5() {
        let regs = [RegisterInfo::default(); 8];

        let available =
            available_destinations(&regs, 0, Some(1), false, false, GROUP_ADD_RS, 1, true);

        assert!(!available.contains(&5));
    }

    #[test]
    fn prevents_chained_multiplication() {
        let mut regs = [RegisterInfo::default(); 8];
        regs[4].last_op_group = GROUP_MUL_R;

        let available =
            available_destinations(&regs, 0, Some(1), false, false, GROUP_MUL_R, 1, false);

        assert!(!available.contains(&4));

        let relaxed = available_destinations(&regs, 0, Some(1), false, true, GROUP_MUL_R, 1, false);

        assert!(relaxed.contains(&4));
    }

    #[test]
    fn avoids_repeated_operation_and_parameter() {
        let mut regs = [RegisterInfo::default(); 8];
        regs[6].last_op_group = 1;
        regs[6].last_op_param = 3;

        let available = available_destinations(&regs, 0, Some(2), false, false, 1, 3, false);

        assert!(!available.contains(&6));
    }

    #[test]
    fn single_candidate_consumes_no_randomness() {
        let selected = select_register(&[4], || panic!("No debe consumir u32"));

        assert_eq!(selected, Some(4));
    }

    #[test]
    fn empty_candidates_return_none() {
        assert_eq!(select_register(&[], || 123), None);
    }

    #[test]
    fn random_selection_uses_modulo() {
        assert_eq!(select_register(&[1, 3, 5], || 7), Some(3));
    }

    #[test]
    fn add_rs_forces_r5_as_source() {
        assert_eq!(forced_add_rs_source(&[2, 5], true), Some(5));

        assert_eq!(forced_add_rs_source(&[2, 5], false), None);
    }
}
