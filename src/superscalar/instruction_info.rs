use super::scheduler::{MacroOp, P0, P01, P1, P05, P5, P015};

#[derive(Clone, Copy, Debug)]
pub struct InstructionInfo {
    pub opcode: u8,
    pub name: &'static str,
    pub ops: &'static [MacroOp],
    pub result_op: usize,
    pub dst_op: usize,
    pub src_op: Option<usize>,
}

const fn mop(latency: usize, uop1: u8, uop2: u8, dependent: bool) -> MacroOp {
    MacroOp {
        latency,
        uop1,
        uop2,
        dependent,
    }
}

const SUB: [MacroOp; 1] = [mop(1, P015, 0, false)];
const XOR: [MacroOp; 1] = [mop(1, P015, 0, false)];
const ADD_SHIFT: [MacroOp; 1] = [mop(1, P01, 0, false)];
const MUL: [MacroOp; 1] = [mop(3, P1, 0, false)];
const ROTATE: [MacroOp; 1] = [mop(1, P05, 0, false)];
const ADD_IMM: [MacroOp; 1] = [mop(1, P015, 0, false)];
const XOR_IMM: [MacroOp; 1] = [mop(1, P015, 0, false)];

const MUL_HIGH: [MacroOp; 3] = [
    mop(0, 0, 0, false),
    mop(4, P1, P5, false),
    mop(0, 0, 0, false),
];

const MUL_RECIPROCAL: [MacroOp; 2] = [mop(1, P015, 0, false), mop(3, P1, 0, true)];

pub const INSTRUCTIONS: [InstructionInfo; 14] = [
    InstructionInfo {
        opcode: 0,
        name: "ISUB_R",
        ops: &SUB,
        result_op: 0,
        dst_op: 0,
        src_op: Some(0),
    },
    InstructionInfo {
        opcode: 1,
        name: "IXOR_R",
        ops: &XOR,
        result_op: 0,
        dst_op: 0,
        src_op: Some(0),
    },
    InstructionInfo {
        opcode: 2,
        name: "IADD_RS",
        ops: &ADD_SHIFT,
        result_op: 0,
        dst_op: 0,
        src_op: Some(0),
    },
    InstructionInfo {
        opcode: 3,
        name: "IMUL_R",
        ops: &MUL,
        result_op: 0,
        dst_op: 0,
        src_op: Some(0),
    },
    InstructionInfo {
        opcode: 4,
        name: "IROR_C",
        ops: &ROTATE,
        result_op: 0,
        dst_op: 0,
        src_op: None,
    },
    InstructionInfo {
        opcode: 5,
        name: "IADD_C7",
        ops: &ADD_IMM,
        result_op: 0,
        dst_op: 0,
        src_op: None,
    },
    InstructionInfo {
        opcode: 6,
        name: "IXOR_C7",
        ops: &XOR_IMM,
        result_op: 0,
        dst_op: 0,
        src_op: None,
    },
    InstructionInfo {
        opcode: 7,
        name: "IADD_C8",
        ops: &ADD_IMM,
        result_op: 0,
        dst_op: 0,
        src_op: None,
    },
    InstructionInfo {
        opcode: 8,
        name: "IXOR_C8",
        ops: &XOR_IMM,
        result_op: 0,
        dst_op: 0,
        src_op: None,
    },
    InstructionInfo {
        opcode: 9,
        name: "IADD_C9",
        ops: &ADD_IMM,
        result_op: 0,
        dst_op: 0,
        src_op: None,
    },
    InstructionInfo {
        opcode: 10,
        name: "IXOR_C9",
        ops: &XOR_IMM,
        result_op: 0,
        dst_op: 0,
        src_op: None,
    },
    InstructionInfo {
        opcode: 11,
        name: "IMULH_R",
        ops: &MUL_HIGH,
        result_op: 1,
        dst_op: 0,
        src_op: Some(1),
    },
    InstructionInfo {
        opcode: 12,
        name: "ISMULH_R",
        ops: &MUL_HIGH,
        result_op: 1,
        dst_op: 0,
        src_op: Some(1),
    },
    InstructionInfo {
        opcode: 13,
        name: "IMUL_RCP",
        ops: &MUL_RECIPROCAL,
        result_op: 1,
        dst_op: 1,
        src_op: None,
    },
];

pub fn instruction_info(opcode: u8) -> Option<&'static InstructionInfo> {
    INSTRUCTIONS.get(opcode as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_fourteen_instructions_are_present() {
        for opcode in 0..14 {
            assert_eq!(instruction_info(opcode).unwrap().opcode, opcode);
        }

        assert!(instruction_info(14).is_none());
    }

    #[test]
    fn multiplication_high_has_three_macro_ops() {
        for opcode in [11, 12] {
            let info = instruction_info(opcode).unwrap();
            assert_eq!(info.ops.len(), 3);
            assert_eq!(info.result_op, 1);
            assert_eq!(info.dst_op, 0);
            assert_eq!(info.src_op, Some(1));
        }
    }

    #[test]
    fn reciprocal_has_dependent_multiplication() {
        let info = instruction_info(13).unwrap();

        assert_eq!(info.ops.len(), 2);
        assert!(info.ops[1].dependent);
        assert_eq!(info.ops[1].latency, 3);
    }

    #[test]
    fn every_instruction_has_valid_macro_op_indices() {
        for info in INSTRUCTIONS {
            assert!(info.result_op < info.ops.len());
            assert!(info.dst_op < info.ops.len());

            if let Some(src) = info.src_op {
                assert!(src < info.ops.len());
            }
        }
    }
}
