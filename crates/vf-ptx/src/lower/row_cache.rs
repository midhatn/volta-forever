//! Liveness-driven selection of integer `ldmatrix` A-row operands to cache once per contiguous
//! product run.
//!
//! By default (`VF_ALIGNED_ROWS=1`), each integer `mma` product reloads its A row from shared
//! memory with `ld.volatile.shared.v4.u32` so `ptxas` drops the four registers immediately after
//! the product. That avoids spilling in loops whose products iterate over different A rows before
//! returning to the first (such as B-outer GEMMs, where caching A rows would keep every A row live
//! across the whole tile).
//!
//! When all integer products that read an A row form a contiguous straight-line run of three or
//! more products with no intervening products of another A row (A-outer tiles), caching the row
//! once with `ld.volatile.shared.v4.u32` via `Form::Row` holds at most one product's A operand
//! live at a time, retires the row address immediately, and removes the intervening `volatile`
//! scheduling barriers. We only cache such a run when backward CFG liveness of the function,
//! accounting for remembered B-column gathers and the cached row registers, stays within Volta's
//! per-thread register ceiling (`.maxntid`/`.minnctapersm`/`.maxnreg`, or 255).

use std::collections::{HashMap, HashSet};

use crate::scan::{self, Kind};

use super::parse::{Tensor, is_branch, is_tensor, parse};
use super::types::{Declarations, first_operand};

/// Minimum number of contiguous integer products that must share an A row before caching it.
const MIN_USES: usize = 3;

/// Fixed lowering overhead during an integer MMA sequence: lane-index registers (`%vf_l`,
/// `%vf_ib0..7`) plus two `dp4a` partial-sum temporaries.
const LOWERING_OVERHEAD: usize = 11;

struct IntMma<'a> {
    item: usize,
    a: [&'a str; 4],
    a_len: u8,
    b: [&'a str; 2],
    b_len: u8,
}

impl<'a> IntMma<'a> {
    fn single(item: usize, a: &'a str, b: &'a str) -> Self {
        Self {
            item,
            a: [a, "", "", ""],
            a_len: 1,
            b: [b, ""],
            b_len: 1,
        }
    }

    fn ampere(item: usize, a_slice: &[&'a str], b_slice: &[&'a str]) -> Self {
        let mut a = [""; 4];
        let a_len = a_slice.len().min(4);
        a[..a_len].copy_from_slice(&a_slice[..a_len]);
        let mut b = [""; 2];
        let b_len = b_slice.len().min(2);
        b[..b_len].copy_from_slice(&b_slice[..b_len]);
        Self {
            item,
            a,
            a_len: a_len as u8,
            b,
            b_len: b_len as u8,
        }
    }

    fn a_regs(&self) -> &[&'a str] {
        &self.a[..usize::from(self.a_len)]
    }

    fn b_regs(&self) -> &[&'a str] {
        &self.b[..usize::from(self.b_len)]
    }
}

struct Candidate<'a> {
    reg: &'a str,
    first_item: usize,
    last_item: usize,
}

struct UseSpan {
    count: usize,
    first_mma: usize,
    last_mma: usize,
    first_item: usize,
    last_item: usize,
}

/// Select the subset of `plan_row` registers that can be cached across a contiguous straight-line
/// run of integer MMA products without exceeding Volta's per-thread register ceiling.
///
/// Kept out-of-line so `Plan::new` pays zero stack or code-size overhead on functions without
/// integer `ldmatrix` A-rows (the vast majority of PTX modules).
#[inline(never)]
pub(super) fn select<'a>(
    text: &'a str,
    items: &[scan::Item],
    plan_row: &HashSet<&'a str>,
    changes: &[u32],
    declarations: &Declarations,
    constants16: &HashMap<&'a str, u32>,
    reg_limit: impl FnOnce() -> usize,
) -> HashSet<&'a str> {
    if plan_row.is_empty() {
        return HashSet::new();
    }

    // 1. Collect integer MMA statements and per-register use spans in item order.
    let mut int_mmas: Vec<IntMma<'a>> = Vec::new();
    let mut spans: HashMap<&'a str, UseSpan> = HashMap::new();
    for (index, item) in items.iter().enumerate() {
        let Kind::Statement {
            guarded: false,
            opcode,
            operands,
        } = &item.kind
        else {
            continue;
        };
        let opcode = &text[opcode.clone()];
        if !is_tensor(opcode) || !opcode.starts_with("mma.") {
            continue;
        }
        let operands = &text[operands.clone()];
        let mma = match parse(opcode, operands, constants16) {
            Ok(Tensor::Bytes { a, b, .. }) => IntMma::single(index, a, b),
            Ok(Tensor::AmpereBytes { a, b, .. }) => IntMma::ampere(index, &a, &b),
            _ => continue,
        };
        let mma_pos = int_mmas.len();
        for &a_reg in mma.a_regs() {
            if !plan_row.contains(a_reg) {
                continue;
            }
            spans
                .entry(a_reg)
                .and_modify(|span| {
                    if span.last_mma != mma_pos {
                        span.count += 1;
                        span.last_mma = mma_pos;
                        span.last_item = mma.item;
                    }
                })
                .or_insert(UseSpan {
                    count: 1,
                    first_mma: mma_pos,
                    last_mma: mma_pos,
                    first_item: mma.item,
                    last_item: mma.item,
                });
        }
        int_mmas.push(mma);
    }

    if int_mmas.len() < MIN_USES {
        return HashSet::new();
    }

    // 2. Keep only contiguous straight-line runs (`gap == 0`, single basic block and scope).
    let mut candidates: Vec<Candidate<'a>> = Vec::new();
    for (reg, span) in spans {
        if span.count < MIN_USES {
            continue;
        }
        if span.last_mma - span.first_mma + 1 != span.count {
            continue;
        }
        if changes[span.first_item] != changes[span.last_item] {
            continue;
        }
        let straight_line = items[(span.first_item + 1)..span.last_item]
            .iter()
            .all(|item| match &item.kind {
                Kind::Open | Kind::Close | Kind::Label => false,
                Kind::Line => true,
                Kind::Statement { opcode, .. } => {
                    let op = &text[opcode.clone()];
                    !is_branch(op) && !is_terminator(op)
                }
            });
        if straight_line {
            candidates.push(Candidate {
                reg,
                first_item: span.first_item,
                last_item: span.last_item,
            });
        }
    }
    if candidates.is_empty() {
        return HashSet::new();
    }

    let reg_limit = reg_limit();
    if reg_limit == 0 {
        return HashSet::new();
    }

    // 3. Run backward CFG liveness over virtual GPRs to estimate lowered register pressure.
    let Some(liveness) = build_cfg_liveness(text, items, declarations) else {
        return HashSet::new();
    };

    // Map item index -> instruction index in the CFG.
    let mut item_to_inst: HashMap<usize, usize> = HashMap::with_capacity(liveness.inst_items.len());
    for (inst_idx, &item_idx) in liveness.inst_items.iter().enumerate() {
        item_to_inst.insert(item_idx, inst_idx);
    }

    // Map instruction index -> integer MMA index for fast B-operand lookup during block walks.
    let mut inst_to_mma: HashMap<usize, usize> = HashMap::with_capacity(int_mmas.len());
    for (mma_pos, mma) in int_mmas.iter().enumerate() {
        if let Some(&inst_idx) = item_to_inst.get(&mma.item) {
            inst_to_mma.insert(inst_idx, mma_pos);
        }
    }

    // Group candidates by basic block (each straight-line span lies within a single block).
    let mut by_block: HashMap<usize, Vec<(usize, usize, usize)>> = HashMap::new();
    for (cand_idx, cand) in candidates.iter().enumerate() {
        let (Some(&first_inst), Some(&last_inst)) =
            (item_to_inst.get(&cand.first_item), item_to_inst.get(&cand.last_item))
        else {
            continue;
        };
        let block = liveness.inst_block[first_inst];
        if liveness.inst_block[last_inst] != block {
            continue;
        }
        by_block
            .entry(block)
            .or_default()
            .push((cand_idx, first_inst, last_inst));
    }

    let mut cached = HashSet::new();
    let words = liveness.words;
    let mut live = vec![0u64; words];
    let mut before = vec![0u64; words];

    for (block, block_cands) in by_block {
        let (start, end) = liveness.blocks[block];

        // Forward pass within this basic block: determine [first_gather, last_recall] intervals
        // for each integer-MMA B-operand remembered via `Form::ColumnPair` (`Body::remembered`
        // resets on write to `b` and at block end).
        let mut b_open: HashMap<&'a str, (usize, usize)> = HashMap::new();
        let mut b_intervals: Vec<(usize, usize)> = Vec::new();
        for (offset, written_names) in liveness.inst_written_names[start..end].iter().enumerate() {
            let inst_idx = start + offset;
            // Check if this instruction reads B operands in an integer MMA (before writing dst).
            if let Some(&mma_pos) = inst_to_mma.get(&inst_idx) {
                for &b_reg in int_mmas[mma_pos].b_regs() {
                    b_open
                        .entry(b_reg)
                        .and_modify(|entry| entry.1 = inst_idx)
                        .or_insert((inst_idx, inst_idx));
                }
            }
            // Any write to a tracked B register invalidates its remembered `Form::ColumnPair`.
            for &written_name in written_names {
                if let Some(interval) = b_open.remove(written_name) {
                    b_intervals.push(interval);
                }
            }
        }
        b_intervals.extend(b_open.into_values());

        // Track peak estimated live registers over each candidate's [first_inst, last_inst] span.
        let mut peaks = vec![0usize; block_cands.len()];

        // Backward walk through this basic block starting from `live_out[block]`.
        live.copy_from_slice(&liveness.live_out[block]);
        for inst_idx in (start..end).rev() {
            // before = (live & !kills[inst_idx]) | uses[inst_idx]
            before.copy_from_slice(&live);
            for &reg_id in &liveness.inst_kills[inst_idx] {
                before[reg_id / 64] &= !(1u64 << (reg_id % 64));
            }
            for &reg_id in &liveness.inst_uses[inst_idx] {
                before[reg_id / 64] |= 1u64 << (reg_id % 64);
            }

            // Count how many candidate spans cover `inst_idx`.
            let conc_a = block_cands
                .iter()
                .filter(|&&(_, first, last)| first <= inst_idx && inst_idx <= last)
                .count();
            if conc_a > 0 {
                let mut prog = 0usize;
                for (w_idx, &word) in before.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        prog += usize::from(liveness.reg_widths[w_idx * 64 + bit]);
                        bits &= bits - 1;
                    }
                }
                let live_b = b_intervals
                    .iter()
                    .filter(|&&(g, last)| g <= inst_idx && inst_idx <= last)
                    .count();
                // Each active remembered B-operand expands from 1 register to 8 shuffled registers
                // (+7); each cached A-row replaces 1 `row_at` address register with 4 loaded row
                // registers (+3).
                let est = prog + live_b * 7 + conc_a * 3 + LOWERING_OVERHEAD;
                for (local_i, &(_, first, last)) in block_cands.iter().enumerate() {
                    if first <= inst_idx && inst_idx <= last && est > peaks[local_i] {
                        peaks[local_i] = est;
                    }
                }
            }

            live.copy_from_slice(&before);
        }

        for (local_i, &(cand_idx, _, _)) in block_cands.iter().enumerate() {
            if peaks[local_i] <= reg_limit {
                cached.insert(candidates[cand_idx].reg);
            }
        }
    }

    cached
}

fn is_terminator(opcode: &str) -> bool {
    matches!(opcode.split('.').next(), Some("ret" | "exit" | "trap"))
}

fn writes_first_operand(opcode: &str, operands: &str) -> bool {
    match opcode.split('.').next() {
        Some(
            "st" | "stmatrix" | "cp" | "bar" | "barrier" | "bra" | "brx" | "ret" | "exit" | "trap" | "prefetch"
            | "prefetchu" | "red" | "discard" | "fence" | "membar" | "brkpt" | "nanosleep" | "pmevent" | "mbarrier"
            | "sust" | "sured",
        ) => false,
        Some("call") => operands.trim_start().starts_with('('),
        _ => true,
    }
}

struct CfgLiveness<'a> {
    words: usize,
    reg_widths: Vec<u8>,
    inst_items: Vec<usize>,
    inst_block: Vec<usize>,
    inst_uses: Vec<Vec<usize>>,
    inst_kills: Vec<Vec<usize>>,
    inst_written_names: Vec<Vec<&'a str>>,
    blocks: Vec<(usize, usize)>,
    live_out: Vec<Vec<u64>>,
}

fn build_cfg_liveness<'a>(text: &'a str, items: &[scan::Item], declarations: &Declarations) -> Option<CfgLiveness<'a>> {
    #[derive(Clone, Copy)]
    enum Flow {
        Next,
        Jump,
        Branch,
        Leave,
        MayLeave,
    }

    let mut inst_items: Vec<usize> = Vec::new();
    let mut inst_uses: Vec<Vec<usize>> = Vec::new();
    let mut inst_kills: Vec<Vec<usize>> = Vec::new();
    let mut inst_written_names: Vec<Vec<&'a str>> = Vec::new();
    let mut inst_flow: Vec<(Flow, Option<&'a str>)> = Vec::new();
    let mut labels: HashMap<&'a str, usize> = HashMap::new();
    let mut pending: Vec<&'a str> = Vec::new();

    let mut reg_ids: HashMap<&'a str, usize> = HashMap::new();
    let mut reg_widths: Vec<u8> = Vec::new();

    let mut intern_reg = |name: &'a str| -> Option<usize> {
        if let Some(&id) = reg_ids.get(name) {
            return Some(id);
        }
        let width_bits = declarations.width(name)?;
        if width_bits <= 1 {
            // Predicate registers live in the predicate register file, not the GPR file.
            return None;
        }
        let gprs = width_bits.div_ceil(32) as u8;
        let id = reg_widths.len();
        reg_ids.insert(name, id);
        reg_widths.push(gprs);
        Some(id)
    };

    for (item_idx, item) in items.iter().enumerate() {
        match &item.kind {
            Kind::Label => {
                let name = scan::names(&text[item.range.clone()]).next()?;
                if labels.contains_key(name) || pending.contains(&name) {
                    return None;
                }
                pending.push(name);
            }
            Kind::Open | Kind::Close | Kind::Line => {}
            Kind::Statement {
                guarded,
                opcode,
                operands,
            } => {
                let opcode = &text[opcode.clone()];
                if opcode.starts_with('.') {
                    continue;
                }
                let operands = &text[operands.clone()];
                let flow = match opcode.split('.').next() {
                    Some("bra") => (
                        if *guarded { Flow::Branch } else { Flow::Jump },
                        Some(scan::names(operands).next()?),
                    ),
                    Some("brx") => return None,
                    Some("ret" | "exit" | "trap") => (if *guarded { Flow::MayLeave } else { Flow::Leave }, None),
                    _ => (Flow::Next, None),
                };

                for label in pending.drain(..) {
                    labels.insert(label, inst_items.len());
                }

                let mut uses = Vec::new();
                let mut kills = Vec::new();
                let mut written = Vec::new();
                if writes_first_operand(opcode, operands) {
                    let first = first_operand(operands);
                    let rest = operands.get(first.len()..).unwrap_or("");
                    for name in scan::names(first) {
                        written.push(name);
                        if let Some(id) = intern_reg(name) {
                            if *guarded {
                                uses.push(id);
                            } else {
                                kills.push(id);
                            }
                        }
                    }
                    for name in scan::names(rest) {
                        if let Some(id) = intern_reg(name) {
                            uses.push(id);
                        }
                    }
                } else {
                    for name in scan::names(operands) {
                        if let Some(id) = intern_reg(name) {
                            uses.push(id);
                        }
                    }
                }

                inst_items.push(item_idx);
                inst_uses.push(uses);
                inst_kills.push(kills);
                inst_written_names.push(written);
                inst_flow.push(flow);
            }
        }
    }
    let n = inst_items.len();
    if n == 0 {
        return None;
    }
    for label in pending {
        labels.insert(label, n);
    }

    // Split instructions into basic blocks.
    let mut is_leader = vec![false; n];
    is_leader[0] = true;
    for &target_inst in labels.values() {
        if target_inst < n {
            is_leader[target_inst] = true;
        }
    }
    for (k, (flow, _)) in inst_flow.iter().enumerate() {
        if !matches!(flow, Flow::Next) && k + 1 < n {
            is_leader[k + 1] = true;
        }
    }

    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut inst_block = vec![0usize; n];
    let mut start = 0usize;
    for k in 1..n {
        if is_leader[k] {
            let b = blocks.len();
            blocks.push((start, k));
            for slot in &mut inst_block[start..k] {
                *slot = b;
            }
            start = k;
        }
    }
    let last_b = blocks.len();
    blocks.push((start, n));
    for slot in &mut inst_block[start..n] {
        *slot = last_b;
    }

    let nb = blocks.len();
    let mut succs: Vec<Vec<usize>> = Vec::with_capacity(nb);
    for (b, &(_, end)) in blocks.iter().enumerate() {
        let last = end - 1;
        let (flow, target) = inst_flow[last];
        let mut s = Vec::new();
        let resolve = |label: Option<&str>| -> Option<Option<usize>> {
            let inst = *labels.get(label?)?;
            Some((inst < n).then(|| inst_block[inst]))
        };
        match flow {
            Flow::Next | Flow::MayLeave => {
                if b + 1 < nb {
                    s.push(b + 1);
                }
            }
            Flow::Leave => {}
            Flow::Jump => {
                if let Some(tb) = resolve(target)? {
                    s.push(tb);
                }
            }
            Flow::Branch => {
                if let Some(tb) = resolve(target)? {
                    s.push(tb);
                }
                if b + 1 < nb {
                    s.push(b + 1);
                }
            }
        }
        succs.push(s);
    }

    let words = reg_widths.len().div_ceil(64).max(1);
    let mut block_use = vec![vec![0u64; words]; nb];
    let mut block_def = vec![vec![0u64; words]; nb];
    for (b, &(b_start, b_end)) in blocks.iter().enumerate() {
        let bu = &mut block_use[b];
        let bd = &mut block_def[b];
        for inst in b_start..b_end {
            for &id in &inst_uses[inst] {
                let (w, bit) = (id / 64, 1u64 << (id % 64));
                if bd[w] & bit == 0 {
                    bu[w] |= bit;
                }
            }
            for &id in &inst_kills[inst] {
                bd[id / 64] |= 1u64 << (id % 64);
            }
        }
    }

    let mut live_in = vec![vec![0u64; words]; nb];
    let mut live_out = vec![vec![0u64; words]; nb];
    loop {
        let mut changed = false;
        for b in (0..nb).rev() {
            for w in 0..words {
                let mut out_w = 0u64;
                for &su in &succs[b] {
                    out_w |= live_in[su][w];
                }
                let in_w = block_use[b][w] | (out_w & !block_def[b][w]);
                if out_w != live_out[b][w] || in_w != live_in[b][w] {
                    live_out[b][w] = out_w;
                    live_in[b][w] = in_w;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    Some(CfgLiveness {
        words,
        reg_widths,
        inst_items,
        inst_block,
        inst_uses,
        inst_kills,
        inst_written_names,
        blocks,
        live_out,
    })
}
