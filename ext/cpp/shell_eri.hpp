// Included inside namespace hf, after PairSet. Keep each original AO pair
// index, even for interleaved shell pairs, so the bra and ket never swap.
namespace shell_eri {

constexpr int S = 9;  // four d functions, maximum total degree 8
struct Term { int offset; double bra, ket; };
struct Expansion { std::vector<Term> terms; };
struct Component {
    int ij;
    std::vector<Expansion> prim;
};
struct Group {
    int degree;
    std::vector<Component> rows;
};

static int degree(const Basis& b, int i) {
    return b.lmn[3*i] + b.lmn[3*i+1] + b.lmn[3*i+2];
}

// The basis API supplies components, not shell labels. Coefficients can
// differ between components; only the radial data and degree must agree.
static int shell_end(const Basis& b, int i) {
    int j = i + 1;
    while (j < b.n && degree(b, i) == degree(b, j)
           && std::equal(&b.center[3*i], &b.center[3*i] + 3, &b.center[3*j])
           && std::equal(b.exps.begin()+b.off[i], b.exps.begin()+b.off[i+1],
                         b.exps.begin()+b.off[j], b.exps.begin()+b.off[j+1])) ++j;
    return j;
}

static std::vector<Group> group_pairs(const Basis& b, const PairSet& ps) {
    std::vector<Group> groups;
    for (int i = 0, ie; i < b.n; i = ie) {
        ie = shell_end(b, i);
        for (int j = 0, je; j <= i; j = je) {
            je = shell_end(b, j);
            Group g{degree(b, i) + degree(b, j), {}};
            for (int a = i; a < ie; ++a)
                for (int c = j; c < je && c <= a; ++c) {
                    int ij = a * (a + 1) / 2 + c;
                    const auto& pair = ps.pairs[ij];
                    Component row{ij, std::vector<Expansion>(pair.p.size())};
                    size_t h = 0;
                    for (auto& e : row.prim)
                        for (int x = 0; x <= pair.L[0]; ++x)
                            for (int y = 0; y <= pair.L[1]; ++y)
                                for (int z = 0; z <= pair.L[2]; ++z, ++h)
                                    if (pair.E[h] != 0.0)
                                        e.terms.push_back({(x*S+y)*S+z, pair.E[h], pair.Es[h]});
                    g.rows.push_back(std::move(row));
                }
            groups.push_back(std::move(g));
        }
    }
    return groups;
}

// In-place MD recurrence. Descending Cartesian indices leave the smaller
// indices of layer n+1 intact until their last use in layer n.
static void radial(int l, double alpha, double x, double y, double z, double* r) {
    double f[S];
    boys_all(l, alpha * (x*x + y*y + z*z), f);
    double power = 1;
    for (int n = 0; n <= l; ++n) {
        f[n] *= power;
        power *= -2 * alpha;
    }
    r[0] = f[l];
    for (int n = l-1; n >= 0; --n) {
        const int d = l-n;
        for (int t = d; t > 0; --t)
            for (int u = 0; u <= d-t; ++u)
                for (int v = 0; v <= d-t-u; ++v) {
                    const int k = (t*S+u)*S+v;
                    r[k] = (t > 1 ? (t-1)*r[k-2*S*S] : 0.0) + x*r[k-S*S];
                }
        for (int u = d; u > 0; --u)
            for (int v = 0; v <= d-u; ++v) {
                const int k = u*S+v;
                r[k] = (u > 1 ? (u-1)*r[k-2*S] : 0.0) + y*r[k-S];
            }
        for (int v = d; v > 0; --v)
            r[v] = (v > 1 ? (v-1)*r[v-2] : 0.0) + z*r[v-1];
        r[0] = f[n];
    }
}

struct Entry { const Component *a, *b; double value; };

static void row(const Group& bra, const std::vector<Group>& groups, const PairSet& ps,
                double tol, double* out, std::vector<Entry>& active,
                std::int64_t& computed, std::int64_t& screened) {
    double r[S*S*S];
    const auto& p = ps.pairs[bra.rows.front().ij];
    const auto n = ps.n;
    for (const auto& ket : groups) {
        if (ket.rows.front().ij > bra.rows.back().ij) break;
        active.clear();
        for (const auto& a : bra.rows)
            for (const auto& b : ket.rows) {
                if (b.ij > a.ij) break;
                if (ps.Q[a.ij] * ps.Q[b.ij] < tol) ++screened;
                else active.push_back({&a, &b, 0.0});
            }
        if (active.empty()) continue;
        computed += active.size();
        const auto& q = ps.pairs[ket.rows.front().ij];
        for (size_t ab = 0; ab < p.p.size(); ++ab)
            for (size_t cd = 0; cd < q.p.size(); ++cd) {
                const double pq = p.p[ab]*q.p[cd], sum = p.p[ab]+q.p[cd];
                radial(bra.degree + ket.degree, pq/sum, p.P[3*ab]-q.P[3*cd],
                       p.P[3*ab+1]-q.P[3*cd+1], p.P[3*ab+2]-q.P[3*cd+2], r);
                const double pref = 2 * std::pow(PI, 2.5) / (pq * std::sqrt(sum));
                for (auto& e : active) {
                    double value = 0.0;
                    for (const auto& a : e.a->prim[ab].terms) {
                        double inner = 0.0;
                        for (const auto& b : e.b->prim[cd].terms)
                            inner += b.ket * r[a.offset+b.offset];
                        value += a.bra * inner;
                    }
                    e.value += pref * value;
                }
            }
        for (const auto& e : active) {
            const auto i = ps.pi[e.a->ij], j = ps.pj[e.a->ij];
            const auto k = ps.pi[e.b->ij], l = ps.pj[e.b->ij];
            out[((i*n+j)*n+k)*n+l] = out[((j*n+i)*n+k)*n+l] = e.value;
            out[((i*n+j)*n+l)*n+k] = out[((j*n+i)*n+l)*n+k] = e.value;
            out[((k*n+l)*n+i)*n+j] = out[((l*n+k)*n+i)*n+j] = e.value;
            out[((k*n+l)*n+j)*n+i] = out[((l*n+k)*n+j)*n+i] = e.value;
        }
    }
}
} // namespace shell_eri
