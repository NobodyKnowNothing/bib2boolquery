//! HDBSCAN (Campello et al. 2013) on a precomputed distance matrix: exact port
//! of the reference algorithm with deterministic tie-breaking.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

fn fcmp(a: f64, b: f64) -> std::cmp::Ordering {
    a.partial_cmp(&b).unwrap()
}

fn bfs_hierarchy(hier: &[(usize, usize, f64, usize)], root: usize, n: usize) -> Vec<usize> {
    let mut result = Vec::new();
    let mut todo = vec![root];
    while !todo.is_empty() {
        result.extend(todo.iter().copied());
        let mut nxt = Vec::new();
        for &x in &todo {
            if x >= n {
                let row = hier[x - n];
                nxt.push(row.0);
                nxt.push(row.1);
            }
        }
        todo = nxt;
    }
    result
}

pub struct ClusterInfo {
    pub id: usize,
    pub stability: f64,
}

/// Return (labels, cluster_info). `d`: symmetric, zero diagonal.
pub fn hdbscan(d: &[Vec<f64>], min_cluster_size: usize, min_samples: usize, leaf: bool) -> (Vec<i64>, Vec<ClusterInfo>) {
    let n = d.len();
    if n == 0 {
        return (vec![], vec![]);
    }
    if n == 1 {
        return (vec![-1], vec![]);
    }
    let k = min_samples.min(n).max(1);
    let mut core = Vec::with_capacity(n);
    for i in 0..n {
        let mut row: Vec<f64> = (0..n).map(|j| if j != i { d[i][j] } else { 0.0 }).collect();
        row.sort_by(|a, b| fcmp(*a, *b));
        core.push(row[k - 1]);
    }
    // Prim's MST on mutual reachability, starting at node 0
    let mut in_tree = vec![false; n];
    let mut dist = vec![f64::INFINITY; n];
    let mut src = vec![0usize; n];
    let mut edges: Vec<(usize, usize, f64)> = Vec::with_capacity(n - 1);
    let mut cur = 0usize;
    in_tree[0] = true;
    for _ in 0..n - 1 {
        let mut best: Option<usize> = None;
        let mut best_d = f64::INFINITY;
        for j in 0..n {
            if in_tree[j] {
                continue;
            }
            let mr = core[cur].max(core[j]).max(d[cur][j]);
            if mr < dist[j] {
                dist[j] = mr;
                src[j] = cur;
            }
            if dist[j] < best_d {
                best_d = dist[j];
                best = Some(j);
            }
        }
        let b = best.expect("disconnected distance matrix");
        edges.push((src[b], b, best_d));
        in_tree[b] = true;
        cur = b;
    }
    let mut order: Vec<usize> = (0..edges.len()).collect();
    order.sort_by(|&a, &b| fcmp(edges[a].2, edges[b].2).then_with(|| a.cmp(&b)));
    // single linkage via union-find
    let mut parent: Vec<usize> = (0..2 * n - 1).collect();
    let mut size = vec![0usize; 2 * n - 1];
    for s in size.iter_mut().take(n) {
        *s = 1;
    }
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut hier: Vec<(usize, usize, f64, usize)> = Vec::with_capacity(n - 1);
    for (idx, &e) in order.iter().enumerate() {
        let (a, b, dd) = edges[e];
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        let new = n + idx;
        hier.push((ra, rb, dd, size[ra] + size[rb]));
        parent[ra] = new;
        parent[rb] = new;
        size[new] = size[ra] + size[rb];
    }
    // condense
    let root = 2 * n - 2;
    let mut relabel: HashMap<usize, usize> = HashMap::new();
    relabel.insert(root, n);
    let mut next_label = n + 1;
    let mut ignore: HashSet<usize> = HashSet::new();
    let mut tree: Vec<(usize, usize, f64, usize)> = Vec::new();
    for node in bfs_hierarchy(&hier, root, n) {
        if ignore.contains(&node) || node < n {
            continue;
        }
        let (left, right, dd, _) = hier[node - n];
        let lam = if dd > 0.0 { 1.0 / dd } else { f64::INFINITY };
        let lc = if left >= n { hier[left - n].3 } else { 1 };
        let rc = if right >= n { hier[right - n].3 } else { 1 };
        let rn = relabel[&node];
        if lc >= min_cluster_size && rc >= min_cluster_size {
            relabel.insert(left, next_label);
            next_label += 1;
            tree.push((rn, relabel[&left], lam, lc));
            relabel.insert(right, next_label);
            next_label += 1;
            tree.push((rn, relabel[&right], lam, rc));
        } else if lc < min_cluster_size && rc < min_cluster_size {
            for side in [left, right] {
                for sub in bfs_hierarchy(&hier, side, n) {
                    if sub < n {
                        tree.push((rn, sub, lam, 1));
                    }
                    ignore.insert(sub);
                }
            }
        } else if lc < min_cluster_size {
            relabel.insert(right, rn);
            for sub in bfs_hierarchy(&hier, left, n) {
                if sub < n {
                    tree.push((rn, sub, lam, 1));
                }
                ignore.insert(sub);
            }
        } else {
            relabel.insert(left, rn);
            for sub in bfs_hierarchy(&hier, right, n) {
                if sub < n {
                    tree.push((rn, sub, lam, 1));
                }
                ignore.insert(sub);
            }
        }
    }
    // stability
    let mut births: HashMap<usize, f64> = HashMap::new();
    births.insert(n, 0.0);
    for &(_, c, lam, _) in &tree {
        births.insert(c, lam);
    }
    let mut clusters: BTreeSet<usize> = BTreeSet::new();
    for &(p, c, _, cs) in &tree {
        clusters.insert(p);
        if cs > 1 {
            clusters.insert(c);
        }
    }
    let mut stability: BTreeMap<usize, f64> = clusters.iter().map(|&c| (c, 0.0)).collect();
    for &(p, _, lam, cs) in &tree {
        let bp = births[&p];
        *stability.get_mut(&p).unwrap() += (lam - bp) * cs as f64;
    }
    // selection (root excluded: allow_single_cluster = False)
    let mut children: BTreeMap<usize, Vec<usize>> = clusters.iter().map(|&c| (c, vec![])).collect();
    for &(p, c, _, cs) in &tree {
        if cs > 1 {
            children.get_mut(&p).unwrap().push(c);
        }
    }
    let nodes_desc: Vec<usize> = clusters.iter().rev().copied().filter(|&c| c != n).collect();
    let mut selected: HashMap<usize, bool> = nodes_desc.iter().map(|&c| (c, true)).collect();
    if leaf {
        for &c in &nodes_desc {
            selected.insert(c, children[&c].is_empty());
        }
    } else {
        for &c in &nodes_desc {
            let mut sub = 0.0f64;
            for ch in &children[&c] {
                sub += stability[ch];
            }
            if sub > stability[&c] {
                selected.insert(c, false);
                stability.insert(c, sub);
            } else {
                let mut todo: Vec<usize> = children[&c].clone();
                while let Some(x) = todo.pop() {
                    selected.insert(x, false);
                    todo.extend(children[&x].iter().copied());
                }
            }
        }
    }
    let mut chosen: Vec<usize> = nodes_desc.iter().copied().filter(|c| selected[c]).collect();
    chosen.sort();
    let label_of: HashMap<usize, usize> = chosen.iter().enumerate().map(|(i, &c)| (c, i)).collect();
    let mut up: HashMap<usize, usize> = HashMap::new();
    for &(p, c, _, _) in &tree {
        up.insert(c, p);
    }
    let mut labels = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = up.get(&i).copied();
        let mut lab: i64 = -1;
        while let Some(xx) = x {
            if let Some(&l) = label_of.get(&xx) {
                lab = l as i64;
                break;
            }
            x = up.get(&xx).copied();
        }
        labels.push(lab);
    }
    let info = chosen.iter().map(|c| ClusterInfo { id: label_of[c], stability: stability[c] }).collect();
    (labels, info)
}
