//! Borrowed registers: registers of the program that hold nothing where the translation
//! needs them. Liveness analysis of registers, homes for uniform registers (whole-life by
//! default, or value-flow webs when `enhanced` / `VF_OCCUPANCY=1`), the pool at each
//! instruction, and victims for room-making at level 3.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use crate::decode::{Kind, LETTER_U, for_each_uniform_operand};
use crate::fast::{FastSet, regset_sub, regset_union};
use crate::generated::special::{READ_BARRIER, WRITE_BARRIER};
use crate::pairing::{Flow, unconditional};

#[cfg(test)]
use super::context::entries;
use super::parse::FuncData;
use super::{Refused, RegSet, regset_andnot, regset_empty, regset_or, regset_set, regset_test, unannounced};

/// The last register there is (R255 is RZ): what `Borrowed::top` never goes past.
pub(super) const LAST_REGISTER: u32 = 254;

struct Web {
    u: u32,
    span: Vec<usize>,
    busy: RegSet,
    has_touch: bool,
}

struct WebUnit {
    min_u: u32,
    width: u32,
    total_span_len: usize,
    first_insn: usize,
    members: Vec<usize>,
    pair_firsts: Vec<u32>,
    valid: bool,
}

#[inline]
fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

#[inline]
fn uf_union(parent: &mut [usize], a: usize, b: usize) -> bool {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        parent[rb] = ra;
        true
    } else {
        false
    }
}

#[inline]
fn regset_disjoint(a: &RegSet, b: &RegSet) -> bool {
    (a[0] & b[0]) | (a[1] & b[1]) | (a[2] & b[2]) | (a[3] & b[3]) == 0
}

#[inline]
fn regset_is_zero(a: &RegSet) -> bool {
    (a[0] | a[1] | a[2] | a[3]) == 0
}

#[inline]
fn is_jcal(d: &crate::decode::Decoded) -> bool {
    d.mnemonic == "JCAL" || d.name.starts_with("jcal")
}

/// Precomputed per-function liveness and stack-depth facts shared across borrow-level attempts.
pub(super) struct BorrowedPrepared {
    enhanced: bool,
    busy: Arc<Vec<RegSet>>,
    touch: Arc<Vec<RegSet>>,
    never: RegSet,
    depth: Arc<Vec<Option<i32>>>,
    r1_fixed: bool,
    classic_units: Vec<(u32, u32, Vec<usize>)>,
    late_read_counts: [u32; 256],
    board_costs: [u32; 256],
    webs: Vec<Web>,
    web_units: Vec<WebUnit>,
}

impl BorrowedPrepared {
    pub(super) fn new(fd: &FuncData, flow: &Flow, enhanced: bool) -> Result<Self, Refused> {
        if !flow.known {
            return Err(Refused("the ways through the function are not known".into()));
        }
        let n = fd.src.len();
        let mut reads_r = flow.instr_reads_r.clone();
        let mut writes_r = flow.instr_writes_r.clone();
        let mut reads_u: Vec<u64> = vec![0u64; n];
        let mut writes_u: Vec<u64> = vec![0u64; n];
        let mut every_r: RegSet = regset_empty();
        let mut every_u: u64 = 0;

        let mut late_read_counts = [0u32; 256];
        let mut board_costs = [0u32; 256];
        let mut pair_sites: Vec<(usize, u32)> = Vec::new();
        let mut has_unknown_call = false;
        let mut pair_mask = 0u64;
        if enhanced {
            for &p in &fd.pairs {
                if p < 62 {
                    pair_mask |= 3u64 << p;
                }
            }
        }

        for (i, d) in fd.src.iter().enumerate() {
            for &(letter, x, _) in &d.reads {
                if letter == LETTER_U && x != 63 {
                    reads_u[i] |= 1u64 << x;
                }
            }
            for &(letter, x) in &d.writes {
                if letter == LETTER_U && x != 63 {
                    writes_u[i] |= 1u64 << x;
                }
            }
            regset_union(&mut every_r, &reads_r[i]);
            regset_union(&mut every_r, &writes_r[i]);
            every_u |= reads_u[i] | writes_u[i];

            if enhanced {
                let wb = ((d.word >> WRITE_BARRIER) & 7) as u32;
                let rb = ((d.word >> READ_BARRIER) & 7) as u32;
                let w_cost = if d.kind == Kind::MioSlow { 4u32 } else { 1u32 };
                if wb < 7 {
                    for (wi, &word) in writes_r[i].iter().enumerate() {
                        let mut m = word;
                        while m != 0 {
                            let reg = wi * 64 + m.trailing_zeros() as usize;
                            if reg < 255 {
                                board_costs[reg] += w_cost;
                            }
                            m &= m - 1;
                        }
                    }
                }
                if rb < 7 {
                    for (wi, &word) in reads_r[i].iter().enumerate() {
                        let mut m = word;
                        while m != 0 {
                            let reg = wi * 64 + m.trailing_zeros() as usize;
                            if reg < 255 {
                                board_costs[reg] += w_cost;
                            }
                            m &= m - 1;
                        }
                    }
                }
                if d.kind.is_late() && rb == 7 {
                    for (wi, &word) in reads_r[i].iter().enumerate() {
                        let mut m = word;
                        while m != 0 {
                            let reg = wi * 64 + m.trailing_zeros() as usize;
                            if reg < 255 {
                                late_read_counts[reg] += 1;
                            }
                            m &= m - 1;
                        }
                    }
                }
                if ((reads_u[i] | writes_u[i]) & pair_mask) != 0 {
                    let mut pbuf = Vec::new();
                    for_each_uniform_operand(d, |first, count| {
                        if count == 2 && first < 62 {
                            pbuf.push(first);
                        }
                    });
                    pbuf.sort_unstable();
                    pbuf.dedup();
                    for pf in pbuf {
                        pair_sites.push((i, pf));
                    }
                }
                if is_jcal(d) {
                    has_unknown_call = true;
                }
            }
        }

        let raw_reads_u = if enhanced { reads_u.clone() } else { Vec::new() };
        let raw_writes_u = if enhanced { writes_u.clone() } else { Vec::new() };

        let mut kills_r = writes_r.clone();
        let mut kills_u = writes_u.clone();
        let mut leaves_r: Vec<RegSet> = vec![regset_empty(); n];
        let mut leaves_u: Vec<u64> = vec![0u64; n];

        let mut target_callers: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut callee_bodies: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        let mut exact_targets: HashSet<usize> = HashSet::new();
        let mut exact_ret = if enhanced { vec![false; n] } else { Vec::new() };
        let has_calls = (0..n).any(|i| flow.kind[i] == "call");

        if enhanced && n > 0 {
            for i in 0..n {
                if flow.kind[i] == "call" {
                    if fd.src[i].name.starts_with("call_rel")
                        && let Some(target) = flow.named[i]
                    {
                        target_callers.entry(target).or_default().push(i);
                    } else {
                        // CALL.ABS or unresolved CALL.REL may target any address in the section.
                        has_unknown_call = true;
                    }
                }
            }
            if has_calls {
                let mut main_reachable = vec![false; n];
                let mut work = vec![0usize];
                main_reachable[0] = true;
                while let Some(k) = work.pop() {
                    for &t in &flow.succ[k] {
                        if !main_reachable[t] {
                            main_reachable[t] = true;
                            work.push(t);
                        }
                    }
                }
                for (target, callers) in &target_callers {
                    let mut body = BTreeSet::new();
                    let mut wq = vec![*target];
                    while let Some(k) = wq.pop() {
                        if !body.insert(k) {
                            continue;
                        }
                        wq.extend(flow.succ[k].iter().copied());
                    }
                    if !has_unknown_call && !fd.entered_inside {
                        let all_calls_exact = callers.iter().all(|&c| {
                            fd.src[c].name.starts_with("call_rel") && flow.called.get(&c).is_some_and(Option::is_some)
                        });
                        let isolated = !body.iter().any(|&k| main_reachable[k]);
                        let clean_rets = body.iter().all(|&k| {
                            fd.src[k].mnemonic != "RET" || (fd.src[k].name == "ret__REL" && unconditional(&fd.src[k]))
                        });
                        if all_calls_exact && isolated && clean_rets {
                            exact_targets.insert(*target);
                        }
                    }
                    callee_bodies.insert(*target, body);
                }
                if !exact_targets.is_empty() {
                    loop {
                        let mut drop_targets = Vec::new();
                        for &t in &exact_targets {
                            let shares_inexact_ret = callee_bodies[&t].iter().any(|&k| {
                                fd.src[k].mnemonic == "RET"
                                    && callee_bodies
                                        .iter()
                                        .any(|(&other, obody)| !exact_targets.contains(&other) && obody.contains(&k))
                            });
                            if shares_inexact_ret {
                                drop_targets.push(t);
                            }
                        }
                        if drop_targets.is_empty() {
                            break;
                        }
                        for t in drop_targets {
                            exact_targets.remove(&t);
                        }
                    }
                    for &t in &exact_targets {
                        for &k in &callee_bodies[&t] {
                            if fd.src[k].mnemonic == "RET" {
                                exact_ret[k] = true;
                            }
                        }
                    }
                }
            }
        }

        let mut body_seen = FastSet::default();
        let mut work: Vec<usize> = Vec::new();
        for i in 0..n {
            if flow.kind[i] == "call" {
                match flow.called.get(&i) {
                    Some(None) | None => {
                        regset_union(&mut reads_r[i], &every_r);
                        reads_u[i] |= every_u;
                    }
                    Some(Some((alive, ws))) => {
                        regset_union(&mut reads_r[i], alive);
                        regset_union(&mut writes_r[i], ws);
                        if let Some(entry) = flow.named[i] {
                            if enhanced {
                                let body = &callee_bodies[&entry];
                                let exit_u = if exact_targets.contains(&entry) { 0u64 } else { every_u };
                                let mut cal_live: BTreeMap<usize, u64> = body.iter().map(|&k| (k, 0u64)).collect();
                                let mut changed_u = true;
                                while changed_u {
                                    changed_u = false;
                                    for &k in body.iter().rev() {
                                        let mut after = if fd.src[k].mnemonic == "RET" { exit_u } else { 0u64 };
                                        for &t in &flow.succ[k] {
                                            if let Some(&v) = cal_live.get(&t) {
                                                after |= v;
                                            }
                                        }
                                        let ck = if flow.unguarded[k] { raw_writes_u[k] } else { 0 };
                                        let now = raw_reads_u[k] | (after & !ck);
                                        if now != cal_live[&k] {
                                            cal_live.insert(k, now);
                                            changed_u = true;
                                        }
                                    }
                                }
                                reads_u[i] |= cal_live.get(&entry).copied().unwrap_or(0);
                                for &k in body {
                                    writes_u[i] |= raw_writes_u[k];
                                }
                            } else {
                                body_seen.clear();
                                work.clear();
                                work.push(entry);
                                while let Some(k) = work.pop() {
                                    if body_seen.insert(k) {
                                        work.extend_from_slice(&flow.succ[k]);
                                    }
                                }
                                for &k in &body_seen {
                                    for &(letter, x, _) in &fd.src[k].reads {
                                        if letter == LETTER_U && x != 63 {
                                            reads_u[i] |= 1u64 << x;
                                        }
                                    }
                                    for &(letter, x) in &fd.src[k].writes {
                                        if letter == LETTER_U && x != 63 {
                                            writes_u[i] |= 1u64 << x;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                kills_r[i] = regset_empty();
                kills_u[i] = 0;
            } else if enhanced && is_jcal(&fd.src[i]) {
                regset_union(&mut reads_r[i], &every_r);
                reads_u[i] |= every_u;
                kills_r[i] = regset_empty();
                kills_u[i] = 0;
            } else if !flow.unguarded[i] {
                kills_r[i] = regset_empty();
                kills_u[i] = 0;
            }
            if fd.src[i].mnemonic == "RET" && !(enhanced && exact_ret[i]) {
                leaves_r[i] = every_r;
                leaves_u[i] = every_u;
            }
        }

        // Summarize each basic block's backward transfer function (`use`, `kill`, `leave`) and run
        // backward liveness over `nb` blocks only.
        let nb = flow.blocks.len();
        let mut bb_use_r = vec![regset_empty(); nb];
        let mut bb_kill_r = vec![regset_empty(); nb];
        let mut bb_leave_r = vec![regset_empty(); nb];
        let mut bb_use_u = vec![0u64; nb];
        let mut bb_kill_u = vec![0u64; nb];
        let mut bb_leave_u = vec![0u64; nb];

        for (b, &(start_b, end_b)) in flow.blocks.iter().enumerate() {
            let mut use_r = regset_empty();
            let mut use_u = 0u64;
            let mut kill_r = regset_empty();
            let mut kill_u = 0u64;
            for i in (start_b..end_b).rev() {
                if i == end_b - 1 {
                    bb_leave_r[b] = regset_andnot(&leaves_r[i], &kills_r[i]);
                    bb_leave_u[b] = leaves_u[i] & !kills_u[i];
                    use_r = regset_or(&reads_r[i], &bb_leave_r[b]);
                    use_u = reads_u[i] | bb_leave_u[b];
                    kill_r = kills_r[i];
                    kill_u = kills_u[i];
                } else {
                    regset_sub(&mut use_r, &kills_r[i]);
                    regset_union(&mut use_r, &reads_r[i]);
                    use_u = reads_u[i] | (use_u & !kills_u[i]);
                    regset_union(&mut kill_r, &kills_r[i]);
                    kill_u |= kills_u[i];
                    if leaves_r[i] != [0; 4] || leaves_u[i] != 0 {
                        regset_union(&mut use_r, &regset_andnot(&leaves_r[i], &kills_r[i]));
                        use_u |= leaves_u[i] & !kills_u[i];
                    }
                }
            }
            bb_use_r[b] = use_r;
            bb_kill_r[b] = kill_r;
            bb_use_u[b] = use_u;
            bb_kill_u[b] = kill_u;
        }

        let mut bb_live_in_r = vec![regset_empty(); nb];
        let mut bb_live_in_u = vec![0u64; nb];
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..nb).rev() {
                let mut out_r = regset_empty();
                let mut out_u = 0u64;
                for &sb in &flow.bb_succ[b] {
                    regset_union(&mut out_r, &bb_live_in_r[sb]);
                    out_u |= bb_live_in_u[sb];
                }
                let mut new_r = regset_andnot(&out_r, &bb_kill_r[b]);
                regset_union(&mut new_r, &bb_use_r[b]);
                let new_u = bb_use_u[b] | (out_u & !bb_kill_u[b]);
                if new_r != bb_live_in_r[b] || new_u != bb_live_in_u[b] {
                    bb_live_in_r[b] = new_r;
                    bb_live_in_u[b] = new_u;
                    changed = true;
                }
            }
        }

        let mut busy: Vec<RegSet> = vec![regset_empty(); n];
        let mut busy_u: Vec<u64> = vec![0u64; n];
        let mut live_in_r: Vec<RegSet> = if enhanced && !exact_targets.is_empty() {
            vec![regset_empty(); n]
        } else {
            Vec::new()
        };
        let mut live_in_u: Vec<u64> = if enhanced { vec![0u64; n] } else { Vec::new() };
        let mut live_out_u: Vec<u64> = if enhanced && has_calls {
            vec![0u64; n]
        } else {
            Vec::new()
        };
        let mut bb_busy_r: Vec<RegSet> = if enhanced { vec![regset_empty(); nb] } else { Vec::new() };
        let mut bb_any_u: Vec<u64> = if enhanced { vec![0u64; nb] } else { Vec::new() };
        let mut bb_whole_u: Vec<u64> = if enhanced { vec![0u64; nb] } else { Vec::new() };
        let mut bb_touch_u: Vec<u64> = if enhanced { vec![0u64; nb] } else { Vec::new() };

        for (b, &(start_b, end_b)) in flow.blocks.iter().enumerate() {
            let mut live_after_r = regset_empty();
            let mut live_after_u = 0u64;
            for &sb in &flow.bb_succ[b] {
                regset_union(&mut live_after_r, &bb_live_in_r[sb]);
                live_after_u |= bb_live_in_u[sb];
            }
            let mut b_busy_acc = regset_empty();
            let mut b_any = 0u64;
            let mut b_whole = !0u64;
            let mut b_touch = 0u64;
            for i in (start_b..end_b).rev() {
                let mut out_r = live_after_r;
                regset_union(&mut out_r, &leaves_r[i]);
                let out_u = live_after_u | leaves_u[i];
                let live_in_i_r = regset_or(&reads_r[i], &regset_andnot(&out_r, &kills_r[i]));
                let live_in_i_u = reads_u[i] | (out_u & !kills_u[i]);
                let mut bi = live_in_i_r;
                regset_union(&mut bi, &out_r);
                regset_union(&mut bi, &reads_r[i]);
                regset_union(&mut bi, &writes_r[i]);
                busy[i] = bi;
                let bu = live_in_i_u | out_u | reads_u[i] | writes_u[i];
                busy_u[i] = bu;
                if enhanced {
                    live_in_u[i] = live_in_i_u;
                    if !live_out_u.is_empty() {
                        live_out_u[i] = out_u;
                    }
                    if !live_in_r.is_empty() {
                        live_in_r[i] = live_in_i_r;
                    }
                    regset_union(&mut b_busy_acc, &bi);
                    b_any |= bu;
                    b_touch |= raw_reads_u[i] | raw_writes_u[i];
                    if i + 1 < end_b {
                        b_whole &= live_in_u[i + 1];
                    } else {
                        b_whole &= bu;
                    }
                }
                live_after_r = live_in_i_r;
                live_after_u = live_in_i_u;
            }
            if enhanced {
                bb_busy_r[b] = b_busy_acc;
                bb_any_u[b] = b_any;
                bb_whole_u[b] = b_whole;
                bb_touch_u[b] = b_touch;
            }
        }

        // Propagate caller-preserved registers and uniform registers back into exact callees.
        if enhanced && !exact_targets.is_empty() {
            let mut ret_to_exact: HashMap<usize, Vec<usize>> = HashMap::new();
            let mut exact_body_nodes: BTreeSet<usize> = BTreeSet::new();
            for &target in &exact_targets {
                for &k in &callee_bodies[&target] {
                    exact_body_nodes.insert(k);
                    if exact_ret[k] {
                        ret_to_exact.entry(k).or_default().push(target);
                    }
                }
            }
            let exact_vec: Vec<usize> = exact_body_nodes.into_iter().collect();
            let mut changed_c = true;
            while changed_c {
                changed_c = false;
                for &k in exact_vec.iter().rev() {
                    let mut out_r = leaves_r[k];
                    let mut out_u = leaves_u[k];
                    if let Some(targets_at_k) = ret_to_exact.get(&k) {
                        for &target in targets_at_k {
                            for &c in &target_callers[&target] {
                                for &t in &flow.succ[c] {
                                    regset_union(&mut out_r, &live_in_r[t]);
                                    out_u |= live_in_u[t];
                                }
                            }
                        }
                    }
                    for &t in &flow.succ[k] {
                        regset_union(&mut out_r, &live_in_r[t]);
                        out_u |= live_in_u[t];
                    }
                    let new_r = regset_or(&reads_r[k], &regset_andnot(&out_r, &kills_r[k]));
                    let new_u = reads_u[k] | (out_u & !kills_u[k]);
                    if new_r != live_in_r[k] || new_u != live_in_u[k] {
                        live_in_r[k] = new_r;
                        live_in_u[k] = new_u;
                        changed_c = true;
                    }
                }
            }
            for &k in &exact_vec {
                let mut out_r = leaves_r[k];
                let mut out_u = leaves_u[k];
                if let Some(targets_at_k) = ret_to_exact.get(&k) {
                    for &target in targets_at_k {
                        for &c in &target_callers[&target] {
                            for &t in &flow.succ[c] {
                                regset_union(&mut out_r, &live_in_r[t]);
                                out_u |= live_in_u[t];
                            }
                        }
                    }
                }
                for &t in &flow.succ[k] {
                    regset_union(&mut out_r, &live_in_r[t]);
                    out_u |= live_in_u[t];
                }
                live_out_u[k] = out_u;
                let mut br = live_in_r[k];
                regset_union(&mut br, &out_r);
                regset_union(&mut br, &reads_r[k]);
                regset_union(&mut br, &writes_r[k]);
                let bu = live_in_u[k] | out_u | reads_u[k] | writes_u[k];
                busy[k] = br;
                busy_u[k] = bu;
                let bb = flow.block_of[k];
                regset_union(&mut bb_busy_r[bb], &br);
                bb_any_u[bb] |= bu;
            }
        }

        // Registers that some instruction writes late without saying when are never borrowed.
        let mut never = regset_empty();
        for (i, d) in fd.src.iter().enumerate() {
            if unannounced(d) {
                regset_union(&mut never, &flow.instr_writes_r[i]);
            }
        }
        let touch: Vec<RegSet> = (0..n).map(|i| regset_or(&reads_r[i], &writes_r[i])).collect();
        for b in &mut busy {
            regset_union(b, &never);
        }
        if enhanced {
            for b in &mut bb_busy_r {
                regset_union(b, &never);
            }
        }

        // Compute R1 stack depth along reachable paths from instruction 0.
        let mut depth: Vec<Option<i32>> = vec![None; n];
        let mut r1_fixed = n > 1;
        if n > 1 {
            let mut work: Vec<(usize, i32)> = flow.succ[0].iter().map(|&t| (t, 0i32)).collect();
            while let Some((i, at)) = work.pop() {
                if !r1_fixed {
                    break;
                }
                if let Some(existing) = depth[i] {
                    if existing != at {
                        r1_fixed = false;
                    }
                    continue;
                }
                depth[i] = Some(at);
                let mut after = at;
                if (writes_r[i][0] & 2) != 0 {
                    let d = &fd.src[i];
                    if d.name == "iadd3_imm__RsIR_RIR"
                        && d.op_or(crate::generated::fields::OP_RD, 255) == 1
                        && d.op_or(crate::generated::fields::OP_RA, 255) == 1
                        && d.op_or(crate::generated::fields::OP_RC, 255) == 255
                        && flow.unguarded[i]
                        && d.op_or(crate::generated::fields::OP_RA_AT_NEGATE, 0) == 0
                        && d.op_or(crate::generated::fields::OP_RC_AT_NEGATE, 0) == 0
                    {
                        let sb = d.op_or(crate::generated::fields::OP_SB, 0);
                        let imm = sb as i32;
                        after = at - imm;
                    } else {
                        r1_fixed = false;
                    }
                }
                for &t in &flow.succ[i] {
                    work.push((t, after));
                }
                if flow.kind[i] == "call"
                    && flow.called.get(&i).is_some_and(Option::is_some)
                    && let Some(entry) = flow.named[i]
                {
                    work.push((entry, at));
                }
            }
        }

        if !enhanced {
            let mut pairs_mask = 0u64;
            for &u in &fd.pairs {
                if u < 64 {
                    pairs_mask |= 1u64 << u;
                }
            }
            let mut unit_meta: Vec<(u32, u32)> = Vec::new();
            let mut unit_of_u = [u16::MAX; 64];
            let mut relevant_mask = 0u64;
            for &u in &fd.uniform {
                if u > 0 && ((pairs_mask >> (u - 1)) & 1) != 0 {
                    continue;
                }
                let width: u32 = if u < 64 && ((pairs_mask >> u) & 1) != 0 { 2 } else { 1 };
                let uidx = unit_meta.len() as u16;
                unit_meta.push((u, width));
                if u < 64 {
                    unit_of_u[u as usize] = uidx;
                    relevant_mask |= 1u64 << u;
                    if width == 2 && u + 1 < 64 {
                        unit_of_u[(u + 1) as usize] = uidx;
                        relevant_mask |= 1u64 << (u + 1);
                    }
                }
            }
            let mut unit_spans: Vec<Vec<usize>> = vec![Vec::new(); unit_meta.len()];
            for (i, &bu) in busy_u.iter().enumerate() {
                let mut active = bu & relevant_mask;
                while active != 0 {
                    let ureg = active.trailing_zeros() as usize;
                    let sp = &mut unit_spans[unit_of_u[ureg] as usize];
                    if sp.last() != Some(&i) {
                        sp.push(i);
                    }
                    active &= active - 1;
                }
            }
            let mut classic_units: Vec<(u32, u32, Vec<usize>)> = unit_meta
                .into_iter()
                .zip(unit_spans)
                .map(|((u, w), sp)| (u, w, sp))
                .collect();
            classic_units.sort_by(|a, b| b.2.len().cmp(&a.2.len()).then(a.0.cmp(&b.0)));

            return Ok(Self {
                enhanced: false,
                busy: Arc::new(busy),
                touch: Arc::new(touch),
                never,
                depth: Arc::new(depth),
                r1_fixed,
                classic_units,
                late_read_counts: [0u32; 256],
                board_costs: [0u32; 256],
                webs: Vec::new(),
                web_units: Vec::new(),
            });
        }

        // Enhanced mode: BB-accelerated SSA uniform value-flow webs and 64-bit pair coupling.
        let mut webs: Vec<Web> = Vec::new();
        let mut web_units: Vec<WebUnit> = Vec::new();
        let active_u_mask = every_u & ((1u64 << 63) - 1);
        if active_u_mask != 0 && !fd.uniform.is_empty() && n > 0 {
            if has_calls {
                bb_whole_u.fill(0);
            }
            let return_sites: Vec<usize> = if has_calls {
                (0..n)
                    .filter(|&j| fd.src[j].name.starts_with("call_rel") && j + 1 < n)
                    .map(|j| j + 1)
                    .collect()
            } else {
                Vec::new()
            };
            let has_pairs = !pair_sites.is_empty();
            let mut is_pair_insn: Vec<bool> = if has_pairs { vec![false; n] } else { Vec::new() };
            for &(pi, _) in &pair_sites {
                is_pair_insn[pi] = true;
            }
            let mut web_of_pair_insn: HashMap<(usize, u32), usize> = if has_pairs {
                HashMap::with_capacity(pair_sites.len() * 2)
            } else {
                HashMap::new()
            };

            let mut u_list: Vec<u32> = fd
                .uniform
                .iter()
                .copied()
                .filter(|&u| u < 63 && (active_u_mask >> u) & 1 != 0)
                .collect();
            u_list.sort_unstable();
            u_list.dedup();

            let mut parent: Vec<usize> = vec![0usize; n];
            let mut root_to_wid: Vec<u32> = Vec::new();
            let mut touched_roots: Vec<usize> = Vec::new();
            let mut active_bbs: Vec<usize> = Vec::with_capacity(nb);

            for &u in &u_list {
                let bit = 1u64 << u;
                active_bbs.clear();
                let mut components = 0usize;
                for (b, (&any_u, &whole_u)) in bb_any_u.iter().zip(&bb_whole_u).enumerate() {
                    if (any_u & bit) == 0 {
                        continue;
                    }
                    active_bbs.push(b);
                    let (s, e) = flow.blocks[b];
                    if (whole_u & bit) != 0 {
                        parent[s] = s;
                        components += 1;
                    } else {
                        for (off, &bu) in busy_u[s..e].iter().enumerate() {
                            if (bu & bit) != 0 {
                                parent[s + off] = s + off;
                                components += 1;
                            }
                        }
                    }
                }
                if active_bbs.is_empty() {
                    continue;
                }
                for &b in &active_bbs {
                    let (s, e) = flow.blocks[b];
                    if (bb_whole_u[b] & bit) != 0 {
                        for &t in &flow.succ[e - 1] {
                            if (live_in_u[t] & bit) != 0 && uf_union(&mut parent, s, t) {
                                components -= 1;
                            }
                        }
                    } else {
                        for i in s..e {
                            if (busy_u[i] & bit) == 0 {
                                continue;
                            }
                            if i + 1 < e {
                                if (live_in_u[i + 1] & bit) != 0 && uf_union(&mut parent, i, i + 1) {
                                    components -= 1;
                                }
                            } else {
                                for &t in &flow.succ[i] {
                                    if (live_in_u[t] & bit) != 0 && uf_union(&mut parent, i, t) {
                                        components -= 1;
                                    }
                                }
                            }
                            if has_calls && fd.src[i].name == "ret__REL" && !exact_ret[i] {
                                for &t in &return_sites {
                                    if (live_in_u[t] & bit) != 0 && uf_union(&mut parent, i, t) {
                                        components -= 1;
                                    }
                                }
                            }
                            if flow.kind[i] == "call"
                                && flow.called.get(&i).is_some_and(Option::is_some)
                                && let Some(entry) = flow.named[i]
                            {
                                if (live_in_u[entry] & bit) != 0 && uf_union(&mut parent, i, entry) {
                                    components -= 1;
                                }
                                if ((writes_u[i] & live_out_u[i]) & bit) != 0 {
                                    for &k in &callee_bodies[&entry] {
                                        if (raw_writes_u[k] & bit) != 0 && uf_union(&mut parent, i, k) {
                                            components -= 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if components == 1 {
                    let wid = webs.len();
                    let mut acc = regset_empty();
                    let mut span: Vec<usize> = Vec::new();
                    let mut has_touch = false;
                    for &b in &active_bbs {
                        let (s, e) = flow.blocks[b];
                        if (bb_whole_u[b] & bit) != 0 {
                            span.extend(s..e);
                            regset_union(&mut acc, &bb_busy_r[b]);
                            has_touch |= (bb_touch_u[b] & bit) != 0;
                        } else {
                            for i in s..e {
                                if (busy_u[i] & bit) != 0 {
                                    span.push(i);
                                    regset_union(&mut acc, &busy[i]);
                                    has_touch |= ((raw_reads_u[i] | raw_writes_u[i]) & bit) != 0;
                                }
                            }
                        }
                    }
                    if has_pairs {
                        for &i in &span {
                            if is_pair_insn[i] {
                                web_of_pair_insn.insert((i, u), wid);
                            }
                        }
                    }
                    webs.push(Web {
                        u,
                        span,
                        busy: acc,
                        has_touch,
                    });
                } else {
                    if root_to_wid.is_empty() {
                        root_to_wid.resize(n, u32::MAX);
                    }
                    touched_roots.clear();
                    let base_wid = webs.len();
                    for &b in &active_bbs {
                        let (s, e) = flow.blocks[b];
                        if (bb_whole_u[b] & bit) != 0 {
                            let r = uf_find(&mut parent, s);
                            let mut wid = root_to_wid[r];
                            if wid == u32::MAX {
                                wid = webs.len() as u32;
                                root_to_wid[r] = wid;
                                touched_roots.push(r);
                                webs.push(Web {
                                    u,
                                    span: Vec::new(),
                                    busy: regset_empty(),
                                    has_touch: false,
                                });
                            }
                            let idx = wid as usize;
                            webs[idx].span.extend(s..e);
                            regset_union(&mut webs[idx].busy, &bb_busy_r[b]);
                            webs[idx].has_touch |= (bb_touch_u[b] & bit) != 0;
                            if has_pairs {
                                for (off, &isp) in is_pair_insn[s..e].iter().enumerate() {
                                    if isp {
                                        web_of_pair_insn.insert((s + off, u), idx);
                                    }
                                }
                            }
                        } else {
                            for i in s..e {
                                if (busy_u[i] & bit) == 0 {
                                    continue;
                                }
                                let r = uf_find(&mut parent, i);
                                let mut wid = root_to_wid[r];
                                if wid == u32::MAX {
                                    wid = webs.len() as u32;
                                    root_to_wid[r] = wid;
                                    touched_roots.push(r);
                                    webs.push(Web {
                                        u,
                                        span: Vec::new(),
                                        busy: regset_empty(),
                                        has_touch: false,
                                    });
                                }
                                let idx = wid as usize;
                                webs[idx].span.push(i);
                                regset_union(&mut webs[idx].busy, &busy[i]);
                                webs[idx].has_touch |= ((raw_reads_u[i] | raw_writes_u[i]) & bit) != 0;
                                if has_pairs && is_pair_insn[i] {
                                    web_of_pair_insn.insert((i, u), idx);
                                }
                            }
                        }
                    }
                    let _ = base_wid;
                    for &r in &touched_roots {
                        root_to_wid[r] = u32::MAX;
                    }
                }
            }

            let nw = webs.len();
            if pair_sites.is_empty() {
                web_units.reserve(nw);
                for (wid, w) in webs.iter().enumerate() {
                    web_units.push(WebUnit {
                        min_u: w.u,
                        width: 1,
                        total_span_len: w.span.len(),
                        first_insn: w.span[0],
                        members: vec![wid],
                        pair_firsts: Vec::new(),
                        valid: true,
                    });
                }
            } else {
                let mut unit_parent: Vec<usize> = (0..nw).collect();
                for &(i, first) in &pair_sites {
                    if let (Some(&w0), Some(&w1)) =
                        (web_of_pair_insn.get(&(i, first)), web_of_pair_insn.get(&(i, first + 1)))
                    {
                        uf_union(&mut unit_parent, w0, w1);
                    }
                }
                let mut root_to_uid = vec![u32::MAX; nw];
                let mut unit_members: Vec<Vec<usize>> = Vec::new();
                let mut unit_pair_firsts: Vec<Vec<u32>> = Vec::new();
                for wid in 0..nw {
                    let r = uf_find(&mut unit_parent, wid);
                    let uid = if root_to_uid[r] == u32::MAX {
                        let id = unit_members.len() as u32;
                        root_to_uid[r] = id;
                        unit_members.push(Vec::new());
                        unit_pair_firsts.push(Vec::new());
                        id
                    } else {
                        root_to_uid[r]
                    };
                    unit_members[uid as usize].push(wid);
                }
                for &(i, first) in &pair_sites {
                    if let Some(&w0) = web_of_pair_insn.get(&(i, first)) {
                        let r = uf_find(&mut unit_parent, w0);
                        let uid = root_to_uid[r] as usize;
                        unit_pair_firsts[uid].push(first);
                    }
                }
                let mut seen_stamp: Vec<u32> = Vec::new();
                let mut stamp = 0u32;
                web_units.reserve(unit_members.len());
                for (members, mut pfirsts) in unit_members.into_iter().zip(unit_pair_firsts) {
                    let min_u = members.iter().map(|&w| webs[w].u).min().unwrap();
                    let max_u = members.iter().map(|&w| webs[w].u).max().unwrap();
                    let width = max_u - min_u + 1;
                    let first_insn = members.iter().map(|&w| webs[w].span[0]).min().unwrap_or(0);
                    let total_span_len = if members.len() == 1 {
                        webs[members[0]].span.len()
                    } else {
                        if seen_stamp.is_empty() {
                            seen_stamp.resize(n, 0);
                        }
                        stamp += 1;
                        let mut cnt = 0usize;
                        for &w in &members {
                            for &i in &webs[w].span {
                                if seen_stamp[i] != stamp {
                                    seen_stamp[i] = stamp;
                                    cnt += 1;
                                }
                            }
                        }
                        cnt
                    };
                    pfirsts.sort_unstable();
                    pfirsts.dedup();
                    let valid = width == 1 || pfirsts.iter().all(|&f| (f - min_u).is_multiple_of(2));
                    web_units.push(WebUnit {
                        min_u,
                        width,
                        total_span_len,
                        first_insn,
                        members,
                        pair_firsts: pfirsts,
                        valid,
                    });
                }
            }
            web_units.sort_by(|a, b| {
                b.total_span_len
                    .cmp(&a.total_span_len)
                    .then(b.width.cmp(&a.width))
                    .then(a.min_u.cmp(&b.min_u))
                    .then(a.first_insn.cmp(&b.first_insn))
            });
        }

        Ok(Self {
            enhanced: true,
            busy: Arc::new(busy),
            touch: Arc::new(touch),
            never,
            depth: Arc::new(depth),
            r1_fixed,
            classic_units: Vec::new(),
            late_read_counts,
            board_costs,
            webs,
            web_units,
        })
    }

    pub(super) fn instantiate(&self, fd: &FuncData, all_in_memory: bool, top_override: Option<u32>) -> Borrowed {
        let n = fd.src.len();
        let top = match top_override {
            Some(t) => t.max(fd.highest),
            None => fd.highest,
        }
        .min(LAST_REGISTER);

        if !self.enhanced {
            let mut taken: Vec<RegSet> = vec![regset_empty(); n];
            let mut homes: HashMap<u32, u32> = HashMap::new();
            let mut spans: HashMap<u32, Vec<usize>> = HashMap::new();
            let mut used: HashSet<u32> = HashSet::new();

            if !all_in_memory {
                for (u, width, span) in &self.classic_units {
                    let width = *width;
                    let mut union = regset_empty();
                    for &i in span {
                        regset_union(&mut union, &self.busy[i]);
                        regset_union(&mut union, &taken[i]);
                    }
                    let mut r = 2u32;
                    let upper = top + 2 - width;
                    let found = loop {
                        if r >= upper {
                            break None;
                        }
                        let all_clear = (0..width).all(|k| !regset_test(&union, r + k));
                        if all_clear {
                            break Some(r);
                        }
                        r += width;
                    };
                    if let Some(r) = found {
                        for k in 0..width {
                            homes.insert(*u + k, r + k);
                            spans.insert(*u + k, span.clone());
                            used.insert(r + k);
                        }
                        for &i in span {
                            for k in 0..width {
                                regset_set(&mut taken[i], r + k);
                            }
                        }
                    }
                }
            }

            return Borrowed {
                top,
                highest: fd.highest,
                enhanced: false,
                busy: Arc::clone(&self.busy),
                taken,
                touch: Arc::clone(&self.touch),
                never: self.never,
                homes,
                spans,
                late_read_counts: [0u32; 256],
                board_costs: [0u32; 256],
                home_at_insn: Vec::new(),
                web_homes: Vec::new(),
                unhomed_u: HashSet::new(),
                unhomed_pairs: HashSet::new(),
                used,
                everything: false,
                slots: HashMap::new(),
                predicate_slots: HashMap::new(),
                frame_bytes: 0,
                depth: Arc::clone(&self.depth),
                r1_fixed: self.r1_fixed,
                room: false,
                from_r1: false,
                spill: 0,
            };
        }

        // Enhanced mode: web-homed placement.
        let mut taken: Vec<RegSet> = vec![regset_empty(); n];
        let mut unit_reg: Vec<Option<u32>> = vec![None; self.web_units.len()];
        let mut unhomed_u: HashSet<u32> = HashSet::new();
        let mut unhomed_pairs: HashSet<u32> = HashSet::new();
        let mut any_taken = regset_empty();

        let mark_unhomed = |unit: &WebUnit, unhomed_u: &mut HashSet<u32>, unhomed_pairs: &mut HashSet<u32>| {
            for &wid in &unit.members {
                unhomed_u.insert(self.webs[wid].u);
            }
            for &f in &unit.pair_firsts {
                unhomed_pairs.insert(f);
                unhomed_u.insert(f);
                unhomed_u.insert(f + 1);
            }
        };

        if all_in_memory {
            for unit in &self.web_units {
                mark_unhomed(unit, &mut unhomed_u, &mut unhomed_pairs);
            }
        } else {
            for (uid, unit) in self.web_units.iter().enumerate() {
                if !unit.valid || unit.width > top {
                    mark_unhomed(unit, &mut unhomed_u, &mut unhomed_pairs);
                    continue;
                }
                let mut small_buf = [regset_empty(); 4];
                let mut heap_buf: Vec<RegSet> = Vec::new();
                let union_by_off: &mut [RegSet] = if unit.width <= 4 {
                    &mut small_buf[..unit.width as usize]
                } else {
                    heap_buf.resize(unit.width as usize, regset_empty());
                    &mut heap_buf
                };
                for &wid in &unit.members {
                    let w = &self.webs[wid];
                    let off = (w.u - unit.min_u) as usize;
                    union_by_off[off] = regset_or(&union_by_off[off], &w.busy);
                    let mut rem = regset_andnot(&any_taken, &union_by_off[off]);
                    if !regset_is_zero(&rem) {
                        for &i in &w.span {
                            let ti = taken[i];
                            if !regset_disjoint(&ti, &rem) {
                                union_by_off[off] = regset_or(&union_by_off[off], &ti);
                                rem = regset_andnot(&rem, &ti);
                                if regset_is_zero(&rem) {
                                    break;
                                }
                            }
                        }
                    }
                }
                let step = if unit.width == 1 { 1u32 } else { 2 };
                let upper = top + 2 - unit.width;
                let mut r = 2u32;
                let found = loop {
                    if r >= upper {
                        break None;
                    }
                    let all_clear = (0..unit.width).all(|off| !regset_test(&union_by_off[off as usize], r + off));
                    if all_clear {
                        break Some(r);
                    }
                    r += step;
                };
                if let Some(r) = found {
                    unit_reg[uid] = Some(r);
                    for &wid in &unit.members {
                        let w = &self.webs[wid];
                        let reg = r + (w.u - unit.min_u);
                        regset_set(&mut any_taken, reg);
                        for &i in &w.span {
                            regset_set(&mut taken[i], reg);
                        }
                    }
                } else {
                    mark_unhomed(unit, &mut unhomed_u, &mut unhomed_pairs);
                }
            }
            // At levels 1 and 2, any UR in `unhomed_u` already gets a dedicated register above
            // `highest`. Drop any homed unit whose members are all already in `unhomed_u` (saves
            // zero registers and wastes borrowed slots) or that leaves a UR in `unhomed_u` with
            // zero raw touches in its unhomed webs (e.g. phantom liveness from CALL.ABS).
            if !unhomed_u.is_empty() {
                let mut any_dropped = false;
                loop {
                    let mut unhomed_has_touch = 0u64;
                    for (uid, unit) in self.web_units.iter().enumerate() {
                        if unit_reg[uid].is_none() {
                            for &wid in &unit.members {
                                let w = &self.webs[wid];
                                if w.has_touch {
                                    unhomed_has_touch |= 1u64 << w.u;
                                }
                            }
                        }
                    }
                    let mut dropped = false;
                    for (uid, unit) in self.web_units.iter().enumerate() {
                        if unit_reg[uid].is_some() {
                            let all_already_unhomed =
                                unit.members.iter().all(|&wid| unhomed_u.contains(&self.webs[wid].u));
                            let has_phantom_unhomed = unit.members.iter().any(|&wid| {
                                let u = self.webs[wid].u;
                                unhomed_u.contains(&u) && ((unhomed_has_touch >> u) & 1) == 0
                            });
                            if all_already_unhomed || has_phantom_unhomed {
                                unit_reg[uid] = None;
                                mark_unhomed(unit, &mut unhomed_u, &mut unhomed_pairs);
                                dropped = true;
                                any_dropped = true;
                            }
                        }
                    }
                    if !dropped {
                        break;
                    }
                }
                if any_dropped {
                    for t in &mut taken {
                        *t = regset_empty();
                    }
                    for (uid, unit) in self.web_units.iter().enumerate() {
                        if let Some(r) = unit_reg[uid] {
                            for &wid in &unit.members {
                                let w = &self.webs[wid];
                                let reg = r + (w.u - unit.min_u);
                                for &i in &w.span {
                                    regset_set(&mut taken[i], reg);
                                }
                            }
                        }
                    }
                }
            }
        }

        let any_homed = unit_reg.iter().any(Option::is_some);
        let mut home_at_insn: Vec<Vec<(u32, u32)>> = if any_homed { vec![Vec::new(); n] } else { Vec::new() };
        let mut web_homes: Vec<(u32, u32, Vec<usize>)> = Vec::new();
        let mut used: HashSet<u32> = HashSet::new();
        if any_homed {
            for (uid, unit) in self.web_units.iter().enumerate() {
                if let Some(r) = unit_reg[uid] {
                    for &wid in &unit.members {
                        let w = &self.webs[wid];
                        let reg = r + (w.u - unit.min_u);
                        web_homes.push((w.u, reg, w.span.clone()));
                        for &i in &w.span {
                            home_at_insn[i].push((w.u, reg));
                        }
                        used.insert(reg);
                    }
                }
            }
        }
        web_homes.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        for entry in &mut home_at_insn {
            entry.sort_unstable_by_key(|&(u, _)| u);
        }

        Borrowed {
            top,
            highest: fd.highest,
            enhanced: true,
            busy: Arc::clone(&self.busy),
            taken,
            touch: Arc::clone(&self.touch),
            never: self.never,
            homes: HashMap::new(),
            spans: HashMap::new(),
            late_read_counts: self.late_read_counts,
            board_costs: self.board_costs,
            home_at_insn,
            web_homes,
            unhomed_u,
            unhomed_pairs,
            used,
            everything: false,
            slots: HashMap::new(),
            predicate_slots: HashMap::new(),
            frame_bytes: 0,
            depth: Arc::clone(&self.depth),
            r1_fixed: self.r1_fixed,
            room: false,
            from_r1: false,
            spill: 0,
        }
    }
}

/// Registers of the program that hold nothing where the translation needs registers: homes for
/// uniform registers through their lives (or value-flow webs in enhanced mode), and an even
/// register and the next at an instruction whose sequence computes into two (the pool).
/// `docs/translator.md`, "Registers".
pub(super) struct Borrowed {
    /// The highest register that may be taken: the program's highest, or above it with a
    /// budget (`instantiate`); never past `LAST_REGISTER`.
    pub(super) top: u32,
    /// The function's own highest register (before any budget override).
    pub(super) highest: u32,
    /// Whether web-homed borrowing and narrowed scoreboard waits are active (`VF_OCCUPANCY=1`).
    pub(super) enhanced: bool,
    /// At each instruction: a bit set of registers that are alive, read or written there.
    pub(super) busy: Arc<Vec<RegSet>>,
    /// At each instruction: a bit set of registers taken by homes of uniform registers.
    pub(super) taken: Vec<RegSet>,
    /// At each instruction: a bit set of registers read or written by the instruction itself
    /// (for `victims_at`: registers the instruction does not touch can be put in the frame).
    pub(super) touch: Arc<Vec<RegSet>>,
    /// A bit set of registers that some instruction writes late without saying when
    /// (never borrowed as victims either).
    pub(super) never: RegSet,
    /// Classic mode (`!enhanced`): `{uniform register: ordinary register it lives in}`.
    pub(super) homes: HashMap<u32, u32>,
    /// Classic mode (`!enhanced`): `{uniform register with a home: the instructions of its life}`.
    pub(super) spans: HashMap<u32, Vec<usize>>,
    /// Enhanced mode (`enhanced`): per-register count of unannounced late (`is_late()`, `rb == 7`) reads.
    pub(super) late_read_counts: [u32; 256],
    /// Enhanced mode (`enhanced`): weighted per-register count of scoreboard-bound (`wb < 7` or `rb < 7`) accesses.
    pub(super) board_costs: [u32; 256],
    /// Enhanced mode (`enhanced`): per-instruction `(u, r)` sorted by `u`.
    pub(super) home_at_insn: Vec<Vec<(u32, u32)>>,
    /// Enhanced mode (`enhanced`): homed value-flow webs `(u, r, sorted_insn_indices)` for `MAP.lives`.
    pub(super) web_homes: Vec<(u32, u32, Vec<usize>)>,
    /// Enhanced mode (`enhanced`): uniform registers that still have at least one unhomed web.
    pub(super) unhomed_u: HashSet<u32>,
    /// Enhanced mode (`enhanced`): 64-bit pair heads with an unhomed pair web.
    pub(super) unhomed_pairs: HashSet<u32>,
    /// The ordinary registers taken for homes or for the pool.
    pub(super) used: HashSet<u32>,
    /// Level 3: everything at the instruction.
    pub(super) everything: bool,
    /// {uniform register: its word in the frame}.
    pub(super) slots: HashMap<u32, u32>,
    /// Held uniform predicates whose value must survive an interval with every register busy.
    pub(super) predicate_slots: HashMap<u32, u32>,
    /// The frame size in bytes (a multiple of 16).
    pub(super) frame_bytes: u32,
    /// Where the stack pointer is at each instruction: `depth[i]` is how far R1 is, before
    /// instruction i, under where the first instruction puts it. None when the depth is not
    /// known at that instruction. The program moves R1 by `IADD3 R1, R1, imm` only.
    pub(super) depth: Arc<Vec<Option<i32>>>,
    /// Whether the depth of R1 is known everywhere the first instruction leads.
    pub(super) r1_fixed: bool,
    /// Whether room is made where no register holds nothing (VF_BORROW >= 5): registers
    /// the instruction does not touch are put in the frame and brought back.
    pub(super) room: bool,
    /// Whether the frame is addressed from R1 itself (the stack pointer), not from a base
    /// register loaded from c[0x0][0x28].
    pub(super) from_r1: bool,
    /// The most registers any single instruction put away at once (for the final frame size).
    pub(super) spill: u32,
}

impl Borrowed {
    #[cfg(test)]
    pub(super) fn new(fd: &FuncData, all_in_memory: bool, top_override: Option<u32>) -> Result<Self, Refused> {
        Self::new_with_mode(fd, all_in_memory, top_override, false)
    }

    #[cfg(test)]
    pub(super) fn new_enhanced(fd: &FuncData, all_in_memory: bool, top_override: Option<u32>) -> Result<Self, Refused> {
        Self::new_with_mode(fd, all_in_memory, top_override, true)
    }

    #[cfg(test)]
    fn new_with_mode(
        fd: &FuncData,
        all_in_memory: bool,
        top_override: Option<u32>,
        enhanced: bool,
    ) -> Result<Self, Refused> {
        let ent = entries(fd);
        let flow = Flow::new_with_facts(&fd.src, &fd.tables, &ent, false);
        let prep = BorrowedPrepared::new(fd, &flow, enhanced)?;
        Ok(prep.instantiate(fd, all_in_memory, top_override))
    }

    pub(super) fn home_at(&self, i: usize, u: u32) -> Option<u32> {
        if !self.enhanced {
            return self.homes.get(&u).copied();
        }
        self.home_at_insn
            .get(i)?
            .binary_search_by_key(&u, |&(reg_u, _)| reg_u)
            .ok()
            .map(|pos| self.home_at_insn[i][pos].1)
    }

    /// The lowest register that holds nothing at instruction `i`, or the lowest run of `width`
    /// registers from an even one: no home of a uniform register alive there, and not among
    /// `given` (a bit set: what the same instruction was given already). None when there is none.
    /// In enhanced mode, caps at `highest.min(top)` below level 3 and prefers registers with fewer
    /// scoreboard waits and unannounced late reads.
    pub(super) fn free_at(&self, i: usize, width: u32, given: &RegSet) -> Option<u32> {
        let held = regset_or(&regset_or(&self.busy[i], &self.taken[i]), given);
        if !self.enhanced {
            let upper = self.top + 2 - width;
            let step = if width == 1 { 1u32 } else { 2 };
            let mut r = 2u32;
            loop {
                if r >= upper {
                    return None;
                }
                let all_clear = (0..width).all(|k| !regset_test(&held, r + k));
                if all_clear {
                    return Some(r);
                }
                r += step;
            }
        }
        let cap = if self.everything {
            self.top
        } else {
            self.highest.min(self.top)
        };
        if cap + 2 <= width {
            return None;
        }
        let upper = cap + 2 - width;
        let step = if width == 1 { 1u32 } else { 2 };
        let mut best: Option<(u32, u32)> = None;
        let mut r = 2u32;
        while r < upper {
            if (0..width).all(|k| !regset_test(&held, r + k)) {
                let cost: u32 = (0..width)
                    .map(|k| {
                        let idx = (r + k) as usize;
                        self.late_read_counts[idx] + self.board_costs[idx]
                    })
                    .sum();
                if cost == 0 {
                    return Some(r);
                }
                if best.is_none_or(|(bc, _)| cost < bc) {
                    best = Some((cost, r));
                }
            }
            r += step;
        }
        best.map(|(_, r)| r)
    }

    /// Where no register holds nothing: the lowest register, or run of `width` from an even
    /// one, that instruction `i` neither reads nor writes itself, that is no home there, was
    /// not given already, and receives no result that nothing announces: registers that hold
    /// something for the program, to be put in the frame for the time of the sequence and
    /// brought back after it (`Ctx::make_room`). None when there is none.
    pub(super) fn victims_at(&self, i: usize, width: u32, given: &RegSet) -> Option<u32> {
        let mut held = regset_or(&regset_or(&self.touch[i], &self.taken[i]), given);
        held = regset_or(&held, &self.never);
        regset_set(&mut held, 0);
        regset_set(&mut held, 1);
        let upper = self.highest + 2 - width;
        let step = if width == 1 { 1u32 } else { 2 };
        let mut r = 2u32;
        loop {
            if r >= upper {
                return None;
            }
            let all_clear = (0..width).all(|k| !regset_test(&held, r + k));
            if all_clear {
                return Some(r);
            }
            r += step;
        }
    }

    /// A register that holds nothing at any instruction of `span` and is no home there:
    /// taken through all of it. For a uniform predicate held in a register between the
    /// instructions that name it, at level 3. None when there is none.
    pub(super) fn kept(&mut self, span: &[usize]) -> Option<u32> {
        let mut union = regset_empty();
        for &i in span {
            regset_union(&mut union, &self.busy[i]);
            regset_union(&mut union, &self.taken[i]);
        }
        for r in 2..=self.top {
            if !regset_test(&union, r) {
                for &i in span {
                    regset_set(&mut self.taken[i], r);
                }
                self.used.insert(r);
                return Some(r);
            }
        }
        None
    }

    /// A word of the frame for each uniform register that has no home (the two of a pair
    /// side by side, the lower one first). Returns the size of the frame in bytes.
    pub(super) fn assign_slots(&mut self, uniform: &[u32], pairs: &HashSet<u32>) -> u32 {
        let mut slot = 0u32;
        if self.enhanced {
            let mut list: Vec<u32> = self.unhomed_u.iter().copied().collect();
            list.sort_unstable();
            for &u in &list {
                if u > 0 && self.unhomed_pairs.contains(&(u - 1)) {
                    continue;
                }
                if self.unhomed_pairs.contains(&u) {
                    self.slots.insert(u, slot);
                    self.slots.insert(u + 1, slot + 1);
                    slot += 2;
                } else {
                    self.slots.insert(u, slot);
                    slot += 1;
                }
            }
        } else {
            for &u in uniform {
                if self.homes.contains_key(&u) || (u > 0 && pairs.contains(&(u - 1))) {
                    continue;
                }
                if pairs.contains(&u) {
                    self.slots.insert(u, slot);
                    self.slots.insert(u + 1, slot + 1);
                    slot += 2;
                } else {
                    self.slots.insert(u, slot);
                    slot += 1;
                }
            }
        }
        self.frame_bytes = 4 * slot;
        if !self.frame_bytes.is_multiple_of(16) {
            self.frame_bytes = (self.frame_bytes + 15) & !15;
        }
        self.frame_bytes
    }

    /// Where frame word `word` is, from the top of the thread's local memory (what the stack
    /// pointer starts at): the frame is right under it.
    pub(super) fn slot_offset(&self, word: u32) -> i64 {
        4 * i64::from(word) - i64::from(self.frame_bytes)
    }

    pub(super) fn slot_count(&self) -> u32 {
        (self.slots.len() + self.predicate_slots.len()) as u32
    }
}
