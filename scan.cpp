// Fixed five-column ADNI scan. Counts retain repeated bootstrap occurrences.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

extern "C" void fit_tree(int n, int q, const double* features, const double* x,
                         const int* ordered, const int* bag, int hard,
                         int* sizes, int* splits, double* cuts, double* gains) {
    std::vector<int> count(n), node(n, 1);
    for (int k = 0; k < n; ++k) ++count[bag[k]];
    sizes[1] = n;
    for (int path = 1; path < 8; ++path) {
        const int size = sizes[path];
        if (size < 40) continue;
        std::vector<double> total(q, 0.0), left(q);
        for (int id = 0; id < n; ++id) if (node[id] == path && count[id]) {
            const double* f = features + id*q;
            for (int a = 0; a < q; ++a) total[a] += count[id]*f[a];
        }
        for (int j = 0; j < 5; ++j) {
            int nl = 0;
            double previous = 0.0, best = -1.0, midpoint = 0.0;
            std::fill(left.begin(), left.end(), 0.0);
            for (int k = 0; k < n; ++k) {
                const int id = ordered[j*n+k];
                if (node[id] != path || !count[id]) continue;
                const double value = x[id*5+j];
                if (nl >= 20 && size-nl >= 20 && previous < value) {
                    const double w = double(nl)/size;
                    double g = 0.0;
                    for (int a = 0; a < q; ++a) {
                        const double delta = left[a]-w*total[a];
                        g += delta*delta;
                    }
                    g /= (double(nl)*(size-nl)*q);
                    const double tol = hard ? 0.0 : 8*std::numeric_limits<double>::epsilon()*std::max(g,std::abs(best));
                    if (g > best + tol) {
                        best = g;
                        midpoint = previous/2.0 + value/2.0;
                        if (midpoint <= previous) midpoint = value;
                    }
                }
                previous = value;
                nl += count[id];
                const double* f = features + id*q;
                for (int a = 0; a < q; ++a) left[a] += count[id]*f[a];
            }
            const double tol = hard ? 1e-13/size :
                8*std::numeric_limits<double>::epsilon()*std::max(best,gains[path]);
            if (best > (hard ? 0.0 : 1e-10) && best > gains[path]+tol) {
                splits[path] = j+1;
                cuts[path] = midpoint;
                gains[path] = best;
            }
        }
        if (splits[path]) for (int id = 0; id < n; ++id) if (node[id] == path) {
            node[id] = 2*path + (x[id*5+splits[path]-1] >= cuts[path]);
            sizes[node[id]] += count[id];
        }
    }
}
