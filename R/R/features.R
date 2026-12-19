# Fixed ordered reference-pair banks and feature-centroid objectives.
# Reference count r and pair budget m are separate; Q is the latter in this API.
sbf_positive_int <- function(x,name) {
  if(length(x)!=1 || !is.finite(x) || x<1 || x!=floor(x) || x>.Machine$integer.max) stop(name,' must be a positive integer.')
  as.integer(x)
}
# Sample with replacement (including diagonals), or enumerate all r^2 pairs.
sbf_bank <- function(reference,geometry,h=1,Q=256,mode=c('sampled','complete'),pairs=NULL,kind=c('sigmoid','hard')) {
  mode <- match.arg(mode); kind<-match.arg(kind); r <- length(reference)
  explicit_pairs <- !is.null(pairs)
  if(!r) stop('Empty reference set.')
  if(length(h)!=1 || !is.finite(h) || h<=0) stop('h must be finite and positive.')
  if(is.null(pairs)) {
    if(mode=='complete') pairs <- as.matrix(expand.grid(seq_len(r),seq_len(r)))
    else { Q <- sbf_positive_int(Q,'Q'); pairs <- cbind(sample.int(r,Q,TRUE),sample.int(r,Q,TRUE)) }
  }
  if(!is.matrix(pairs) || ncol(pairs)!=2 || nrow(pairs)<1 || any(!is.finite(pairs)) || any(pairs!=floor(pairs)) || any(pairs<1|pairs>r)) stop('Invalid reference pairs.')
  storage.mode(pairs) <- 'integer'
  centers_id <- unique(pairs[,1]); centers <- reference[centers_id]
  radii <- vapply(seq_len(nrow(pairs)),function(q) geometry$distance(reference[[pairs[q,1]]],reference[[pairs[q,2]]]),numeric(1))
  list(centers=centers,center_matrix=do.call(rbind,centers),center_index=match(pairs[,1],centers_id),radii=radii,
       h=h,Q=nrow(pairs),pairs=pairs,geometry=geometry,kind=kind,mode=if(explicit_pairs) 'explicit' else mode)
}
# Rows correspond to response objects; columns to the stored reference pairs.
sbf_features <- function(objects,bank,backend='R') {
  d <- sbf_distances(objects,bank$centers,bank$geometry,backend)
  if(identical(bank$kind,'hard')) {
    if(bank$geometry$type %in% c('sphere','shape_geodesic')) {
      z<-sweep(cos(d[,bank$center_index,drop=FALSE]),2,cos(bank$radii),'-')
      return(matrix(as.numeric(z >= -64*.Machine$double.eps),length(objects),bank$Q))
    }
    z<-sweep(-d[,bank$center_index,drop=FALSE],2,bank$radii,'+')
    return(matrix(as.numeric(z>=0),length(objects),bank$Q))
  }
  if(backend=='cpp') {
    if(!exists('sbf_features_cpp',mode='function')) stop('Call sbf_compile() before backend="cpp".')
    return(sbf_features_cpp(d,bank$center_index,bank$radii,bank$h))
  }
  z <- sweep(-d[,bank$center_index,drop=FALSE],2,bank$radii,'+')/bank$h
  matrix(plogis(z),length(objects),bank$Q)
}
# Value/gradient of 1/(2Q) sum_q (feature_q(y)-target_q)^2.
sbf_objective <- function(y,target,bank,gradient=FALSE) {
  if(length(target)!=bank$Q || any(!is.finite(target))) stop('Invalid feature centroid.')
  if(identical(bank$kind,'hard')) {
    if(gradient)stop('Hard-ball objectives do not use the sigmoid gradient.')
    f<-as.numeric(sbf_features(list(y),bank))
    return(mean((f-target)^2)/2)
  }
  if(identical(bank$backend,'cpp') && exists('sbf_shape_objective_cpp',mode='function') &&
     bank$geometry$type %in% c('preshape','shape_geodesic')) {
    out<-sbf_shape_objective_cpp(y,target,bank$center_matrix,bank$center_index,bank$radii,bank$h,
              bank$geometry$object_dim[1],bank$geometry$object_dim[2],bank$geometry$type=='shape_geodesic',gradient)
    if(!gradient)return(out$value)
    out$gradient<-bank$geometry$project(y,out$gradient)
    return(out)
  }
  if(identical(bank$backend,'cpp') && exists('sbf_objective_cpp',mode='function') &&
     (bank$geometry$euclidean || bank$geometry$type=='sphere')) {
    out <- sbf_objective_cpp(y,target,bank$center_matrix,bank$center_index,bank$radii,bank$h,bank$geometry$type=='sphere',gradient)
    if(!gradient)return(out$value)
    out$gradient<-bank$geometry$project(y,out$gradient)
    return(out)
  }
  f <- as.numeric(sbf_features(list(y),bank)); residual <- f-target
  value <- mean(residual^2)/2
  if(!gradient) return(value)
  coef <- -residual*f*(1-f)/(bank$h*bank$Q)
  totals <- numeric(length(bank$centers))
  grouped <- rowsum(coef,bank$center_index,reorder=FALSE)
  totals[as.integer(rownames(grouped))] <- grouped[,1]
  grad <- numeric(length(y))
  for(j in which(totals!=0)) grad <- grad+totals[j]*bank$geometry$grad_distance(y,bank$centers[[j]])
  list(value=value,gradient=bank$geometry$project(y,grad),features=f)
}
