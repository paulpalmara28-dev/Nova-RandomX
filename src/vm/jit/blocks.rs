use crate::vm::compiler::CompiledInstruction;
use crate::vm::opcodes::VmOpcode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerBlock {
    pub start: usize,
    pub end: usize,
}

pub fn is_jit_integer(opcode: VmOpcode) -> bool {
    matches!(
        opcode,
        VmOpcode::IaddM
            | VmOpcode::IxorM
            | VmOpcode::IsubM
            | VmOpcode::ImulM
            | VmOpcode::IaddRs
            | VmOpcode::IsubR
            | VmOpcode::ImulR
            | VmOpcode::ImulhR
            | VmOpcode::IsmulhR
            | VmOpcode::ImulRcp
            | VmOpcode::InegR
            | VmOpcode::IxorR
            | VmOpcode::IrorR
            | VmOpcode::IrolR
            | VmOpcode::IswapR
    )
}

pub fn find_integer_blocks(compiled: &[CompiledInstruction]) -> Vec<IntegerBlock> {
    let mut blocks = Vec::new();
    let mut index = 0;

    while index < compiled.len() {
        if !is_jit_integer(compiled[index].decoded_opcode) {
            index += 1;
            continue;
        }

        let start = index;

        while index < compiled.len() && is_jit_integer(compiled[index].decoded_opcode) {
            index += 1;
        }

        blocks.push(IntegerBlock { start, end: index });
    }

    blocks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::compiler::compile_program;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::opcodes::decode_opcode;

    fn opcode_for(target: VmOpcode) -> u8 {
        (0..=255u8)
            .find(|&byte| decode_opcode(byte) == target)
            .unwrap()
    }

    #[test]
    fn detects_integer_blocks() {
        let opcodes = [
            VmOpcode::IaddRs,
            VmOpcode::IxorR,
            VmOpcode::FswapR,
            VmOpcode::ImulR,
            VmOpcode::InegR,
            VmOpcode::FswapR,
            VmOpcode::IsubR,
        ];

        let instructions: Vec<VmInstruction> = opcodes
            .iter()
            .map(|&opcode| VmInstruction {
                opcode: opcode_for(opcode),
                dst: 0,
                src: 1,
                modifier: 0,
                immediate: 3,
            })
            .collect();

        let compiled = compile_program(&instructions).unwrap();
        let blocks = find_integer_blocks(&compiled);

        assert_eq!(
            blocks,
            vec![
                IntegerBlock { start: 0, end: 2 },
                IntegerBlock { start: 3, end: 5 },
                IntegerBlock { start: 6, end: 7 },
            ]
        );

        println!("JIT BLOCKS: 3 bloques detectados correctamente");
    }
}

#[derive(Clone, Debug)]
pub struct BlockMap {
    pub blocks: Vec<IntegerBlock>,
    pub block_at_pc: Vec<Option<usize>>,
}

pub fn build_block_map(compiled: &[CompiledInstruction]) -> BlockMap {
    let blocks = find_integer_blocks(compiled);
    let mut block_at_pc = vec![None; compiled.len()];

    for (block_id, block) in blocks.iter().enumerate() {
        for pc in block.start..block.end {
            block_at_pc[pc] = Some(block_id);
        }
    }

    BlockMap {
        blocks,
        block_at_pc,
    }
}

#[cfg(test)]
mod block_map_tests {
    use super::*;
    use crate::vm::compiler::compile_program;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::opcodes::decode_opcode;

    fn opcode_for(target: VmOpcode) -> u8 {
        (0..=255u8)
            .find(|&byte| decode_opcode(byte) == target)
            .unwrap()
    }

    #[test]
    fn maps_every_integer_pc() {
        let operations = [
            VmOpcode::IaddRs,
            VmOpcode::ImulR,
            VmOpcode::FswapR,
            VmOpcode::IxorR,
            VmOpcode::InegR,
            VmOpcode::FswapR,
            VmOpcode::IsubR,
        ];

        let instructions: Vec<VmInstruction> = operations
            .iter()
            .map(|&opcode| VmInstruction {
                opcode: opcode_for(opcode),
                dst: 0,
                src: 1,
                modifier: 0,
                immediate: 3,
            })
            .collect();

        let compiled = compile_program(&instructions).unwrap();
        let map = build_block_map(&compiled);

        assert_eq!(
            map.block_at_pc,
            vec![Some(0), Some(0), None, Some(1), Some(1), None, Some(2),]
        );

        assert_eq!(map.blocks[1], IntegerBlock { start: 3, end: 5 });

        println!("JIT BLOCK MAP: 7 posiciones verificadas");
    }
}
