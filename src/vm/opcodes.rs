#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmOpcode {
    IaddRs,
    IaddM,
    IsubR,
    IsubM,
    ImulR,
    ImulM,
    ImulhR,
    ImulhM,
    IsmulhR,
    IsmulhM,
    ImulRcp,
    InegR,
    IxorR,
    IxorM,
    IrorR,
    IrolR,
    IswapR,
    FswapR,
    FaddR,
    FaddM,
    FsubR,
    FsubM,
    FscalR,
    FmulR,
    FdivM,
    FsqrtR,
    Cbranch,
    Cfround,
    Istore,
    Nop,
}

pub const OPCODE_FREQUENCIES: [(VmOpcode, u16); 30] = [
    (VmOpcode::IaddRs, 16),
    (VmOpcode::IaddM, 7),
    (VmOpcode::IsubR, 16),
    (VmOpcode::IsubM, 7),
    (VmOpcode::ImulR, 16),
    (VmOpcode::ImulM, 4),
    (VmOpcode::ImulhR, 4),
    (VmOpcode::ImulhM, 1),
    (VmOpcode::IsmulhR, 4),
    (VmOpcode::IsmulhM, 1),
    (VmOpcode::ImulRcp, 8),
    (VmOpcode::InegR, 2),
    (VmOpcode::IxorR, 15),
    (VmOpcode::IxorM, 5),
    (VmOpcode::IrorR, 8),
    (VmOpcode::IrolR, 2),
    (VmOpcode::IswapR, 4),
    (VmOpcode::FswapR, 4),
    (VmOpcode::FaddR, 16),
    (VmOpcode::FaddM, 5),
    (VmOpcode::FsubR, 16),
    (VmOpcode::FsubM, 5),
    (VmOpcode::FscalR, 6),
    (VmOpcode::FmulR, 32),
    (VmOpcode::FdivM, 4),
    (VmOpcode::FsqrtR, 6),
    (VmOpcode::Cbranch, 25),
    (VmOpcode::Cfround, 1),
    (VmOpcode::Istore, 16),
    (VmOpcode::Nop, 0),
];

pub fn decode_opcode(opcode: u8) -> VmOpcode {
    let mut ceiling = 0u16;

    for (operation, frequency) in OPCODE_FREQUENCIES {
        ceiling += frequency;

        if (opcode as u16) < ceiling {
            return operation;
        }
    }

    VmOpcode::Nop
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequencies_cover_256_opcodes() {
        let total: u16 = OPCODE_FREQUENCIES
            .iter()
            .map(|(_, frequency)| *frequency)
            .sum();

        assert_eq!(total, 256);
    }

    #[test]
    fn all_opcodes_decode() {
        for opcode in 0u8..=255 {
            let operation = decode_opcode(opcode);
            assert_ne!(operation, VmOpcode::Nop);
        }
    }

    #[test]
    fn frequency_distribution_matches() {
        for (expected_operation, expected_frequency) in OPCODE_FREQUENCIES {
            let actual = (0u8..=255)
                .filter(|&opcode| decode_opcode(opcode) == expected_operation)
                .count();

            assert_eq!(
                actual, expected_frequency as usize,
                "Frecuencia incorrecta: {:?}",
                expected_operation
            );
        }
    }

    #[test]
    fn known_opcode_boundaries() {
        assert_eq!(decode_opcode(0), VmOpcode::IaddRs);
        assert_eq!(decode_opcode(15), VmOpcode::IaddRs);
        assert_eq!(decode_opcode(16), VmOpcode::IaddM);
        assert_eq!(decode_opcode(22), VmOpcode::IaddM);
        assert_eq!(decode_opcode(23), VmOpcode::IsubR);
    }
}

#[cfg(test)]
mod additional_boundary_tests {
    use super::*;

    #[test]
    fn integer_opcode_boundaries() {
        assert_eq!(decode_opcode(75), VmOpcode::IsmulhM);
        assert_eq!(decode_opcode(76), VmOpcode::ImulRcp);
        assert_eq!(decode_opcode(83), VmOpcode::ImulRcp);
        assert_eq!(decode_opcode(84), VmOpcode::InegR);
        assert_eq!(decode_opcode(85), VmOpcode::InegR);
        assert_eq!(decode_opcode(86), VmOpcode::IxorR);
        assert_eq!(decode_opcode(100), VmOpcode::IxorR);
        assert_eq!(decode_opcode(101), VmOpcode::IxorM);
    }
}
