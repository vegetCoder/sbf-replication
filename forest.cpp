#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

// Each node retains one index per distinct observation and its bootstrap count.
// The kernel is half the squared reference-feature distance, with zero diagonal.
using TieScan = void (*)(const int*, const int*, int, const int*, int, int*, double*, double*);
struct Scan {
    const double *x, *kernel;
    int n, p;
    const std::vector<int>& count;
    double *importance;
    TieScan tie_scan;
    double root_risk = 0, decrease = 0;
    int root_feature = -1;
    double root_cut = 0;

    void grow(const std::vector<int>& ids, int depth) {
        const int u = ids.size();
        int size = 0;
        for (int i : ids) size += count[i];
        if (size < 10 || depth == 19 || u < 2) return;
        std::vector<double> weighted(u*u), rows(u);
        for (int a=0; a<u; ++a) {
            for (int b=0; b<a; ++b) {
                double v = kernel[ids[a]*n+ids[b]]*count[ids[a]]*count[ids[b]];
                weighted[a*u+b] = weighted[b*u+a] = v;
                rows[a] += v;
                rows[b] += v;
            }
        }
        const double total = std::accumulate(rows.begin(), rows.end(), 0.);
        if (!depth) root_risk = total/(size*size);
        if (total == 0) return;
        int feature = -1;
        double best = 0, cut = 0;
        double second = -std::numeric_limits<double>::infinity();
        std::vector<double> coord_best(p,-std::numeric_limits<double>::infinity());
        std::vector<int> order(u);
        for (int j=0; j<p; ++j) {
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return x[ids[a]*p+j] < x[ids[b]*p+j];
            });
            int left_n = 0;
            double left = 0, row_sum = 0;
            for (int k=0; k<u-1; ++k) {
                int a = order[k];
                double within = 0;
                for (int b=0; b<k; ++b) within += weighted[a*u+order[b]];
                left += 2*within;
                row_sum += rows[a];
                left_n += count[ids[a]];
                int right_n = size-left_n;
                double lo = x[ids[a]*p+j], hi = x[ids[order[k+1]]*p+j];
                if (left_n < 5 || right_n < 5 || lo == hi) continue;
                double right = total-2*row_sum+left;
                double gain = (total/size-left/left_n-right/right_n)/size;
                coord_best[j] = std::max(coord_best[j], gain);
                if (gain > best+8*std::numeric_limits<double>::epsilon()*std::max(gain,best)) {
                    second=std::max(second,best);
                    best=gain; feature=j; cut=lo/2+hi/2;
                    if (cut<=lo) cut=hi;
                } else second=std::max(second,gain);
            }
        }
        // Different covariates can encode exactly the same local partition.
        // Replay the archived floating point scan on numerically tied candidates.
        const double tolerance=1e-11*total/(size*size);
        if (second>=best-tolerance) {
            std::vector<int> coords;
            for (int j=0;j<p;++j) if (coord_best[j]>=best-tolerance) coords.push_back(j);
            if (!coords.empty())
                tie_scan(ids.data(),count.data(),u,coords.data(),coords.size(),&feature,&cut,&best);
        }
        if (feature<0) return;
        if (!depth) {root_feature=feature; root_cut=cut;}
        importance[feature] += best*size/n;
        decrease += best*size/n;
        std::vector<int> left_ids, right_ids;
        for (int i : ids) (x[i*p+feature]<cut ? left_ids : right_ids).push_back(i);
        grow(left_ids,depth+1);
        grow(right_ids,depth+1);
    }
};

extern "C" void forest(const double *x, const double *kernel, const int *bags,
                       int n, int p, int trees, double *importance, double *ratios,
                       int *features, double *cuts, TieScan tie_scan) {
    for (int t=0; t<trees; ++t) {
        std::vector<int> count(n), ids;
        for (int i=0; i<n; ++i) ++count[bags[t*n+i]];
        for (int i=0; i<n; ++i) if (count[i]) ids.push_back(i);
        Scan scan{x,kernel,n,p,count,importance,tie_scan};
        scan.grow(ids,0);
        ratios[t] = scan.root_risk ? scan.decrease/scan.root_risk : 0;
        features[t] = scan.root_feature;
        cuts[t] = scan.root_cut;
    }
    for (int j=0; j<p; ++j) importance[j] /= trees;
}
