// Numerical kernels shared by the R and Rcpp interfaces. R owns sampling and
// recursion; these routines consume a fixed bank and retain repeated ball pairs.
// center_index is 1-based at the R boundary. A centroid removes dependence on
// leaf size from objective evaluations. Singular distance derivatives use zero.
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>
#include <vector>
using namespace Rcpp;
// [[Rcpp::plugins(cpp11)]]

// Procrustes alignment removes rotations before comparing normalized shapes.
arma::vec shape_align(const arma::vec& y,const arma::vec& center,int landmarks,int dimension) {
  arma::mat a=arma::reshape(y,landmarks,dimension),b=arma::reshape(center,landmarks,dimension);
  arma::mat u,v;arma::vec singular;
  if(!arma::svd(u,singular,v,b.t()*a))stop("Shape alignment SVD failed.");
  arma::mat correction=arma::eye(dimension,dimension);
  if(arma::det(u*v.t())<0)correction(dimension-1,dimension-1)=-1;
  return arma::vectorise(b*u*correction*v.t());
}

// [[Rcpp::export]]
NumericMatrix sbf_shape_distances_cpp(const arma::mat& objects,const arma::mat& centers,
                                     int landmarks,int dimension,bool geodesic=false) {
  if(landmarks<2 || (dimension!=2 && dimension!=3) || objects.n_cols!=unsigned(landmarks*dimension) || centers.n_cols!=objects.n_cols)stop("Invalid shape dimensions.");
  NumericMatrix out(objects.n_rows,centers.n_rows);
  for(unsigned j=0;j<centers.n_rows;++j) {
    checkUserInterrupt();arma::vec center=centers.row(j).t();
    for(unsigned i=0;i<objects.n_rows;++i) {
      arma::vec y=objects.row(i).t(),aligned=shape_align(y,center,landmarks,dimension);
      out(i,j)=geodesic ? std::acos(std::max(-1.0,std::min(1.0,arma::dot(y,aligned)))) : arma::norm(y-aligned,2);
    }
  }
  return out;
}

// [[Rcpp::export]]
List sbf_shape_objective_cpp(const arma::vec& y,NumericVector target,const arma::mat& centers,
                      IntegerVector center_index,NumericVector radii,double h,
                      int landmarks,int dimension,bool geodesic=false,bool gradient=true) {
  int m=centers.n_rows,d=y.n_elem,q=target.size();
  if(landmarks<2 || (dimension!=2 && dimension!=3) || d!=landmarks*dimension || centers.n_cols!=unsigned(d) || center_index.size()!=q || radii.size()!=q || q<1 || !R_finite(h) || h<=0)stop("Invalid shape objective inputs.");
  arma::mat grad_distance(m,d,arma::fill::zeros);std::vector<double> distances(m),coeff(m,0);
  for(int j=0;j<m;++j) {
    arma::vec aligned=shape_align(y,centers.row(j).t(),landmarks,dimension);
    double co=std::max(-1.0,std::min(1.0,arma::dot(y,aligned)));
    distances[j]=geodesic ? std::acos(co) : arma::norm(y-aligned,2);
    double den=geodesic ? std::sqrt(std::max(0.0,1-co*co)) : distances[j];
    if(gradient && den>=1e-10)grad_distance.row(j)=((co*y-aligned)/den).t();
  }
  NumericVector features(q),grad(d);double loss=0;
  for(int j=0;j<q;++j) {
    int c=center_index[j]-1;if(c<0||c>=m)stop("Invalid shape center index.");
    double z=(radii[j]-distances[c])/h;
    double f=z>=0 ? 1/(1+std::exp(-z)) : std::exp(z)/(1+std::exp(z));
    features[j]=f;double residual=f-target[j];loss+=residual*residual/(2*q);
    if(gradient)coeff[c]-=residual*f*(1-f)/(h*q);
  }
  if(gradient)for(int j=0;j<m;++j)for(int k=0;k<d;++k)grad[k]+=coeff[j]*grad_distance(j,k);
  return List::create(_["value"]=loss,_["gradient"]=grad,_["features"]=features);
}

// One gradient evaluation depends on the feature centroid, never on leaf size.
// Distances and gradients are reused for repeated centers.
// [[Rcpp::export]]
List sbf_objective_cpp(NumericVector y,NumericVector target,NumericMatrix centers,
                      IntegerVector center_index,NumericVector radii,double h,
                      bool sphere,bool gradient=true) {
  int m=centers.nrow(),d=y.size(),q=target.size();
  if(centers.ncol()!=d || center_index.size()!=q || radii.size()!=q || q<1 || h<=0 || !R_finite(h))stop("Invalid objective inputs.");
  std::vector<double> distances(m),cosines(m),coeff(m,0);
  for(int j=0;j<m;++j) {
    double value=0;
    for(int k=0;k<d;++k)value+=sphere ? y[k]*centers(j,k) : (y[k]-centers(j,k))*(y[k]-centers(j,k));
    cosines[j]=std::max(-1.0,std::min(1.0,value));
    distances[j]=sphere ? std::acos(cosines[j]) : std::sqrt(value);
  }
  NumericVector features(q),grad(d);double loss=0;
  for(int j=0;j<q;++j) {
    int c=center_index[j]-1;if(c<0||c>=m)stop("Invalid objective center index.");
    double z=(radii[j]-distances[c])/h;
    double f=z>=0 ? 1/(1+std::exp(-z)) : std::exp(z)/(1+std::exp(z));
    features[j]=f;double residual=f-target[j];loss+=residual*residual/(2*q);
    if(gradient)coeff[c]-=residual*f*(1-f)/(h*q);
  }
  if(gradient) for(int j=0;j<m;++j) {
    double den=sphere ? std::sqrt(std::max(0.0,1-cosines[j]*cosines[j])) : distances[j];
    if(den<(sphere ? 1e-10 : 1e-12))continue;
    for(int k=0;k<d;++k) grad[k]+=coeff[j]*(sphere ? cosines[j]*y[k]-centers(j,k) : y[k]-centers(j,k))/den;
  }
  return List::create(_["value"]=loss,_["gradient"]=grad,_["features"]=features);
}

// Stable sigmoid evaluation; repeated centers share their cached distances.
// [[Rcpp::export]]
NumericMatrix sbf_features_cpp(NumericMatrix distances,IntegerVector centers,
                                NumericVector radii,double h) {
  const int n=distances.nrow(), q=centers.size();
  if(radii.size()!=q || !R_finite(h) || h<=0) stop("Invalid ball feature inputs.");
  NumericMatrix out(n,q);
  for(int j=0;j<q;++j) {
    if(centers[j]<1 || centers[j]>distances.ncol()) stop("Invalid center index.");
    if(j%64==0) checkUserInterrupt();
    for(int i=0;i<n;++i) {
      double z=(radii[j]-distances(i,centers[j]-1))/h;
      out(i,j)= z>=0 ? 1.0/(1.0+std::exp(-z)) : std::exp(z)/(1.0+std::exp(z));
    }
  }
  return out;
}

// Incremental group scan. Bootstrap duplicates remain separate occurrences.
// [[Rcpp::export]]
List sbf_scan_cpp(NumericVector x,NumericMatrix f,int min_leaf,int freq,NumericVector slope) {
  int n=x.size(),q=f.ncol();
  if(f.nrow()!=n || q<1 || min_leaf<1 || freq<1 || (slope.size()!=0 && slope.size()!=n)) stop("Invalid scanner dimensions.");
  std::vector<double> total(q,0.0), sum(q,0.0);
  for(int j=0;j<q;++j) for(int i=0;i<n;++i) total[j]+=f(i,j);
  int nl=0, nc=0; double best=-INFINITY,cut_best=NA_REAL;
  auto score=[&](double cut) {
    int current=nc++;
    if(current%freq || nl<min_leaf || n-nl<min_leaf || !std::isfinite(cut)) return;
    double gain=0;
    for(int j=0;j<q;++j) {
      double delta=sum[j]/nl-(total[j]-sum[j])/(n-nl);
      gain+=delta*delta;
    }
    gain*= (double(nl)/n)*(double(n-nl)/n)/q;
    if(!std::isfinite(best) || gain>best+8*std::numeric_limits<double>::epsilon()*std::max(std::abs(gain),std::abs(best))) {best=gain;cut_best=cut;}
  };
  std::vector<int> ids;
  if(slope.size()==0) {
    ids.resize(n);std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return x[a]<x[b];});
    for(int k=0;k+1<n;++k) {
      if(k%1024==0) checkUserInterrupt();
      for(int j=0;j<q;++j) sum[j]+=f(ids[k],j);
      ++nl;
      if(x[ids[k]]<x[ids[k+1]]) {
        double cut=x[ids[k]]/2+x[ids[k+1]]/2;
        if(cut<=x[ids[k]]) cut=x[ids[k+1]];
        score(cut);
      }
    }
  } else {
    std::vector<double> roots(n);
    for(int i=0;i<n;++i) {
      if(slope[i]>0 || (slope[i]==0 && x[i]<0)) {
        ++nl;for(int j=0;j<q;++j)sum[j]+=f(i,j);
      }
      roots[i]=-x[i]/slope[i];
      if(slope[i]!=0 && std::isfinite(roots[i])) ids.push_back(i);
    }
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return roots[a]<roots[b];});
    auto outside=[](double root,int sign) {
      double cut=root+sign*std::max(1.0,std::abs(root)*.5);
      return std::isfinite(cut) ? cut : sign*std::numeric_limits<double>::max();
    };
    if(!ids.empty())score(outside(roots[ids.front()],-1));
    for(size_t k=0;k<ids.size();) {
      if(k%1024==0) checkUserInterrupt();
      size_t end=k;
      while(end+1<ids.size() && roots[ids[end+1]]==roots[ids[k]]) ++end;
      for(size_t z=k;z<=end;++z) {
        int i=ids[z],direction=slope[i]>0 ? -1 : 1;
        nl+=direction;for(int j=0;j<q;++j)sum[j]+=direction*f(i,j);
      }
      if(end+1<ids.size())score(roots[ids[end]]/2+roots[ids[end+1]]/2);
      k=end+1;
    }
    if(!ids.empty())score(outside(roots[ids.back()],1));
  }
  return List::create(_["cut"]=cut_best,_["gain"]=best);
}
