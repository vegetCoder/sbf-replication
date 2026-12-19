#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
// The Python caller supplies a stable sort of each candidate column.
extern "C" int scan(const double* f, int q, const int* ids, const double* x,
                    int n, int min_leaf, double* scores) {
    std::vector<double> total(q,0.), left(q,0.);
    for(int k=0;k<n;k++) {
        const double* v=f+ids[k]*q;
        for(int j=0;j<q;j++) total[j]+=v[j];
    }
    int best=-1;
    for(int k=1;k<n;k++) {
        const double* v=f+ids[k-1]*q;
        for(int j=0;j<q;j++) left[j]+=v[j];
        if(k<min_leaf || n-k<min_leaf || x[k-1]>=x[k]) continue;
        double s=0., il=1./k, ir=1./(n-k);
        for(int j=0;j<q;j++) {
            double delta=left[j]*il-(total[j]-left[j])*ir;
            s+=delta*delta;
        }
        scores[k]=s/q*(double(k)/n)*(1.-double(k)/n);
        if(best<0 || scores[k]>scores[best]+8*std::numeric_limits<double>::epsilon()*
            std::max(std::abs(scores[k]),std::abs(scores[best]))) best=k;
    }
    return best;
}
