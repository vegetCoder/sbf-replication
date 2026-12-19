# Geometry adapters: encode/decode objects, distances, gradients, feasible steps.
# SPD coordinates are logarithmic or Log-Cholesky; shape coordinates are centered.
sbf_sym <- function(a) (a+t(a))/2
sbf_spectral <- function(a,fun) {
  e <- eigen(sbf_sym(a),symmetric=TRUE)
  e$vectors %*% (fun(e$values)*t(e$vectors))
}
sbf_norm <- function(x) sqrt(sum(x*x))
# Fix the rotational frame by landmark indices, retaining handedness. Equal
# lengths use the first landmark, including ties at floating-point precision.
sbf_shape_frame <- function(y, dims) {
  a <- matrix(y,dims[1],dims[2])
  pick <- function(lengths) which(lengths >= max(lengths)*(1-32*.Machine$double.eps))[1]
  u <- a[pick(rowSums(a*a)),]
  u <- u/sbf_norm(u)
  x <- as.numeric(a %*% u)
  if(dims[2]==2L) return(c(x,as.numeric(a %*% c(-u[2],u[1]))))
  residual <- a - tcrossprod(x,u)
  v <- residual[pick(rowSums(residual*residual)),]
  if(sbf_norm(v)<=32*.Machine$double.eps) return(c(x,rep(0,2*dims[1])))
  v <- v/sbf_norm(v)
  w <- u[c(2,3,1)]*v[c(3,1,2)] - u[c(3,1,2)]*v[c(2,3,1)]
  as.numeric(a %*% cbind(u,v,w))
}

# Return closures sharing one fixed response geometry and object dimensions.
sbf_geometry <- function(type, template) {
  type <- match.arg(type,c('euclidean','sphere','spd','cho_spd','distribution','preshape','shape_geodesic'))
  dims <- dim(template); size <- length(template)
  if (!is.numeric(template) || !size || any(!is.finite(template))) stop('Geometry template must be finite numeric data.')
  if(type %in% c('spd','cho_spd') && (length(dims)!=2L || dims[1]!=dims[2])) stop('SPD objects must be square matrices.')
  if(type %in% c('preshape','shape_geodesic') && (length(dims)!=2L || dims[1]<2L || !dims[2]%in%c(2L,3L))) stop('Shapes must be landmark matrices with 2 or 3 columns.')
  shape <- type %in% c('preshape','shape_geodesic')
  spherical <- type=='sphere' || shape
  euclidean_coords <- !spherical
  dcoord <- if(type=='cho_spd') dims[1]*(dims[1]+1)/2 else size
  norm_unit <- function(x) {
    r <- sbf_norm(x)
    if(!is.finite(r) || r<1e-12) stop('Degenerate sphere/shape object.')
    as.numeric(x/r)
  }
  center_shape <- function(x) {
    a <- matrix(x,dims[1],dims[2]); as.numeric(sweep(a,2,colMeans(a),'-'))
  }
  encode <- function(x) {
    if(!is.numeric(x) || length(x)!=size || any(!is.finite(x)) || !identical(dim(x),dims)) stop('Object dimensions/type differ from the geometry template, or nonfinite value.')
    if(shape) return(norm_unit(center_shape(x)))
    if(type=='sphere') {
      if(abs(sbf_norm(x)-1)>1e-5) stop('Sphere input must have unit norm.')
      return(norm_unit(x))
    }
    if(type %in% c('spd','cho_spd')) {
      if(max(abs(x-t(x)))>1e-8*max(1,max(abs(x)))) stop('SPD input is not symmetric.')
      if(min(eigen(sbf_sym(x),symmetric=TRUE,only.values=TRUE)$values)<=0) stop('SPD input is not positive definite.')
      if(type=='spd') return(as.numeric(sbf_spectral(x,log)))
      l <- t(chol(x)); return(c(l[lower.tri(l)],log(diag(l))))
    }
    if(type=='distribution') {
      if(any(diff(as.numeric(x))<0)) stop('Distribution input must be nondecreasing finite quantiles.')
      return(as.numeric(x)/sqrt(size))
    }
    as.numeric(x)
  }
  decode <- function(z) {
    if(type=='spd') return(sbf_spectral(matrix(z,dims[1]),exp))
    if(type=='cho_spd') {
      p <- dims[1]; k <- p*(p-1)/2; l <- matrix(0,p,p)
      if(k) l[lower.tri(l)] <- z[seq_len(k)]
      diag(l) <- exp(z[k+seq_len(p)]); return(l%*%t(l))
    }
    if(type=='distribution') z <- z*sqrt(size)
    if(!is.null(dims)) return(array(z,dim=dims))
    as.numeric(z)
  }
  align <- function(y,u) {
    if(!shape) return(u)
    a <- matrix(y,dims[1],dims[2]); b <- matrix(u,dims[1],dims[2])
    s <- svd(crossprod(b,a)); corr <- diag(dims[2])
    corr[dims[2],dims[2]] <- if(det(s$u%*%t(s$v))<0) -1 else 1
    as.numeric(b%*%s$u%*%corr%*%t(s$v))
  }
  distance <- function(y,u) {
    if(euclidean_coords) return(sbf_norm(y-u))
    u <- align(y,u); co <- min(1,max(-1,sum(y*u)))
    if(type=='preshape') return(sbf_norm(y-u))
    acos(co)
  }
  project <- function(y,v) {
    if(shape) v <- center_shape(v)
    if(spherical) return(v-sum(y*v)*y)
    if(type=='spd') return(as.numeric(sbf_sym(matrix(v,dims[1]))))
    as.numeric(v)
  }
  retract <- function(y,v) {
    v <- project(y,v)
    if(spherical) {
      nv <- sbf_norm(v)
      z <- if(nv<1e-14) y else cos(nv)*y+sin(nv)*v/nv
      if(shape) z <- center_shape(z)
      return(norm_unit(z))
    }
    z <- y+v
    if(type=='distribution') z <- stats::isoreg(seq_along(z),z)$yf
    if(type=='spd') z <- as.numeric(sbf_sym(matrix(z,dims[1])))
    as.numeric(z)
  }
  grad_distance <- function(y,u) {
    if(euclidean_coords) {
      d <- sbf_norm(y-u)
      return(if(d<1e-12) rep(0,length(y)) else (y-u)/d)
    }
    u <- align(y,u); co <- min(1,max(-1,sum(y*u)))
    den <- if(type=='preshape') sbf_norm(y-u) else sqrt(max(0,1-co*co))
    # At coincidence/cut loci distance is nonsmooth; zero is a conservative
    # choice. Multistart and actual-objective line search handle such starts.
    if(den<1e-10) return(rep(0,length(y)))
    project(y,(co*y-u)/den)
  }
  encode(template)
  list(type=type,dim=dcoord,object_dim=dims,encode=encode,decode=decode,distance=distance,
       grad_distance=grad_distance,project=project,retract=retract,align=align,
       euclidean=euclidean_coords,spherical=spherical)
}

# Pairwise object distances; the optional C++ path uses the same geometry.
sbf_distances <- function(objects, centers, geometry,backend='auto') {
  if(!length(objects) || !length(centers)) return(matrix(numeric(),length(objects),length(centers)))
  if(backend!='R' && geometry$type %in% c('preshape','shape_geodesic') && exists('sbf_shape_distances_cpp',mode='function')) {
    return(sbf_shape_distances_cpp(do.call(rbind,objects),do.call(rbind,centers),
                 geometry$object_dim[1],geometry$object_dim[2],geometry$type=='shape_geodesic'))
  }
  if(geometry$euclidean) {
    a <- do.call(rbind,objects); b <- do.call(rbind,centers)
    # Direct differences avoid cancellation when large nearby coordinates occur.
    out <- vapply(seq_len(nrow(b)),function(j)sqrt(rowSums(sweep(a,2,b[j,],'-')^2)),numeric(nrow(a)))
    return(matrix(out,length(objects),length(centers)))
  }
  if(geometry$type=='sphere') {
    co <- tcrossprod(do.call(rbind,objects),do.call(rbind,centers))
    return(matrix(acos(pmax(-1,pmin(1,co))),length(objects),length(centers)))
  }
  out <- matrix(0,length(objects),length(centers))
  for(j in seq_along(centers)) for(i in seq_along(objects)) out[i,j] <- geometry$distance(objects[[i]],centers[[j]])
  out
}
