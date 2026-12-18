//! Reuse the Boys vector and Coulomb derivatives across a Cartesian shell quartet.
//! Rows retain their original AO indices (including interleaved shell pairs).
use crate::basis::Basis;
use crate::boys::boys_array;
use crate::eri_tab::{pair_index, Pair};
use std::f64::consts::PI;

const S: usize = 9; // four d functions
struct Term {
    offset: usize,
    bra: f64,
    ket: f64,
}
struct Component {
    ij: usize,
    terms: Vec<Vec<Term>>,
}
pub(crate) struct Group {
    degree: usize,
    centers: Vec<[f64; 4]>,
    rows: Vec<Component>,
}

fn shell_end(bs: &Basis, i: usize) -> usize {
    let mut j = i + 1;
    while j < bs.nbf()
        && bs.center(i) == bs.center(j)
        && bs.lmn(i).iter().sum::<i32>() == bs.lmn(j).iter().sum::<i32>()
        && bs.exps[bs.prims(i)] == bs.exps[bs.prims(j)]
    {
        j += 1;
    }
    j
}

pub(crate) fn group_pairs(bs: &Basis, pairs: &[Pair], data: &[f64]) -> Vec<Group> {
    let mut groups = Vec::new();
    let mut i = 0;
    while i < bs.nbf() {
        let ie = shell_end(bs, i);
        let mut j = 0;
        while j <= i {
            let je = shell_end(bs, j);
            let mut rows = Vec::new();
            let mut centers = Vec::new();
            for a in i..ie {
                for b in j..je.min(a + 1) {
                    let ij = pair_index(a, b);
                    let pair = &pairs[ij];
                    let [dx, dy, dz] = pair.dims;
                    let mut pos = pair.start;
                    let mut terms = Vec::with_capacity(pair.nprim);
                    for _ in 0..pair.nprim {
                        if rows.is_empty() {
                            centers.push([data[pos], data[pos+1], data[pos+2], data[pos+3]]);
                        }
                        pos += 4;
                        let mut prim = Vec::new();
                        for x in 0..dx {
                            for y in 0..dy {
                                for z in 0..dz {
                                    let bra = data[pos];
                                    pos += 1;
                                    if bra != 0.0 {
                                        let offset = (x*S + y)*S + z;
                                        let ket = if (x+y+z) % 2 == 0 { bra } else { -bra };
                                        prim.push(Term { offset, bra, ket });
                                    }
                                }
                            }
                        }
                        terms.push(prim);
                    }
                    rows.push(Component { ij, terms });
                }
            }
            groups.push(Group { degree: pairs[rows[0].ij].l, centers, rows });
            j = je;
        }
        i = ie;
    }
    groups
}

// Update x first, then y, then z, in descending order along the updated
// axis. Lower indices still hold the previous layer until their last use.
fn radial(l: usize, alpha: f64, x: f64, y: f64, z: f64, r: &mut [f64; S*S*S]) {
    let mut f = [0.0; S];
    boys_array(l, alpha * (x*x + y*y + z*z), &mut f);
    let mut power = 1.0;
    for v in &mut f[..=l] {
        *v *= power;
        power *= -2.0 * alpha;
    }
    r[0] = f[l];
    for n in (0..l).rev() {
        let d = l - n;
        for t in (1..=d).rev() {
            for u in 0..=d-t {
                for v in 0..=d-t-u {
                    let k = (t*S+u)*S+v;
                    let mut val = x*r[k-S*S];
                    if t > 1 { val += (t-1) as f64 * r[k-2*S*S]; }
                    r[k] = val;
                }
            }
        }
        for u in (1..=d).rev() {
            for v in 0..=d-u {
                let k = u*S+v;
                let mut val = y*r[k-S];
                if u > 1 { val += (u-1) as f64 * r[k-2*S]; }
                r[k] = val;
            }
        }
        for v in (1..=d).rev() {
            let mut val = z*r[v-1];
            if v > 1 { val += (v-1) as f64 * r[v-2]; }
            r[v] = val;
        }
        r[0] = f[n];
    }
}

// Take ownership of each packed output row exactly once, without unsafe writes.
pub(crate) fn group_rows<'a>(groups: &[Group], mut rows: Vec<&'a mut [f64]>)
    -> Vec<Vec<&'a mut [f64]>>
{
    groups.iter().map(|g| g.rows.iter().map(|c| std::mem::take(&mut rows[c.ij])).collect()).collect()
}

pub(crate) fn compute(bra: &Group, groups: &[Group], out: &mut [&mut [f64]],
                      qs: &[f64], screen: f64) -> (u64, u64) {
    let mut r = [0.0; S*S*S];
    let mut active = Vec::new();
    let (mut computed, mut screened) = (0, 0);
    for ket in groups {
        if ket.rows[0].ij > bra.rows.last().unwrap().ij { break; }
        active.clear();
        for (i, a) in bra.rows.iter().enumerate() {
            for b in &ket.rows {
                if b.ij > a.ij { break; }
                if qs[a.ij]*qs[b.ij] < screen {
                    screened += 1;
                } else {
                    active.push((i, a, b, 0.0));
                }
            }
        }
        if active.is_empty() { continue; }
        computed += active.len() as u64;
        for (ab, &[p, px, py, pz]) in bra.centers.iter().enumerate() {
            for (cd, &[q, qx, qy, qz]) in ket.centers.iter().enumerate() {
                let alpha = p*q/(p+q);
                radial(bra.degree + ket.degree, alpha, px-qx, py-qy, pz-qz, &mut r);
                let pref = 2.0 * PI.powf(2.5) / (p*q*(p+q).sqrt());
                for (_, a, b, total) in &mut active {
                    let mut value = 0.0;
                    for x in &a.terms[ab] {
                        let mut inner = 0.0;
                        for y in &b.terms[cd] {
                            inner += y.ket * r[x.offset+y.offset];
                        }
                        value += x.bra * inner;
                    }
                    *total += pref * value;
                }
            }
        }
        for &(i, _, b, value) in &active {
            out[i][b.ij] = value;
        }
    }
    (computed, screened)
}
