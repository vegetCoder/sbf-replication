# One continuous solver is used at leaves and for final forest aggregation.
# A bank and its feature centroid stay fixed for the complete numerical solve.
sbf_solver_control <- function(control=list()) {
  defaults <- list(max_iter=150L, tol=1e-7, step=1, min_step=1e-12,
                   n_starts=3L, radius=Inf, lower=NULL, upper=NULL, seed=0L,solver_scale=NULL)
  if(length(setdiff(names(control), names(defaults)))) stop('Unknown solver control.')
  defaults[names(control)] <- control
  defaults$max_iter <- sbf_positive_int(defaults$max_iter, 'max_iter')
  for(k in c('n_starts','seed')) {
    z <- defaults[[k]]
    if(length(z)!=1L || !is.finite(z) || z<0 || z!=floor(z) || z>.Machine$integer.max)
      stop(k, ' must be a nonnegative integer.')
    defaults[[k]] <- as.integer(z)
  }
  for(k in c('tol','step','min_step'))
    if(length(defaults[[k]])!=1 || !is.finite(defaults[[k]]) || defaults[[k]]<=0)
      stop('Invalid solver ', k)
  if(defaults$min_step>defaults$step) stop('min_step exceeds step.')
  if(!is.null(defaults$solver_scale) &&
     (length(defaults$solver_scale)!=1L || !is.finite(defaults$solver_scale) || defaults$solver_scale<=0))
    stop('solver_scale must be finite and positive.')
  if(length(defaults$radius)!=1 || is.na(defaults$radius) || defaults$radius<=0)
    stop('Invalid radius.')
  if(xor(is.null(defaults$lower), is.null(defaults$upper))) stop('Supply both lower and upper bounds.')
  if(!is.null(defaults$lower)) {
    if(is.finite(defaults$radius)) stop('Use either a coordinate box or a radius constraint.')
    if(length(defaults$lower)!=length(defaults$upper) || any(!is.finite(c(defaults$lower, defaults$upper))) ||
       any(defaults$lower>defaults$upper)) stop('Invalid finite coordinate bounds.')
  }
  defaults
}

sbf_solve <- function(target, bank, starts=NULL, control=list()) {
  # starts: warm starts in encoded coordinates, not candidate output objects.
  # n_starts: additional independent random initializations on the feasible domain.
  ctrl <- sbf_solver_control(control)
  g <- bank$geometry
  d <- g$dim
  if(length(target)!=bank$Q || any(!is.finite(target)) || any(target<0|target>1))
    stop('Invalid feature centroid.')
  if(identical(bank$kind,'hard')) stop('Continuous prediction requires sigmoid features.')
  if(!is.null(ctrl$lower) && length(ctrl$lower)!=d) stop('Bounds differ from the coordinate dimension.')
  if(g$type=='distribution' && !is.null(ctrl$lower) &&
     (length(unique(ctrl$lower))!=1L || length(unique(ctrl$upper))!=1L))
    stop('Quantile prediction uses common lower and upper coordinate bounds.')
  if(g$type=='spd' && !is.null(ctrl$lower)) {
    p <- g$object_dim[1]
    if(max(abs(matrix(ctrl$lower,p)-t(matrix(ctrl$lower,p))))>1e-12 ||
       max(abs(matrix(ctrl$upper,p)-t(matrix(ctrl$upper,p))))>1e-12)
      stop('Log-matrix coordinate bounds must be symmetric.')
  }
  feasible <- function(y) {
    y <- as.numeric(y)
    if(length(y)!=d || any(!is.finite(y))) stop('Invalid start/iterate coordinates.')
    if(g$spherical) {
      if(g$type %in% c('preshape','shape_geodesic')) {
        a <- matrix(y,g$object_dim[1],g$object_dim[2])
        y <- as.numeric(sweep(a,2,colMeans(a),'-'))
      }
      if(sbf_norm(y)<1e-12) stop('Degenerate spherical start.')
      return(y/sbf_norm(y))
    }
    # The geometry adapter enforces the symmetric/monotone coordinate subspace.
    y <- g$retract(y,rep(0,d))
    if(!is.null(ctrl$lower)) y <- pmax(ctrl$lower,pmin(ctrl$upper,y))
    if(is.finite(ctrl$radius) && sbf_norm(y)>ctrl$radius)
      y <- y*ctrl$radius/sbf_norm(y)
    y
  }
  initial <- if(length(starts)) lapply(starts,feasible) else list()
  if(ctrl$n_starts>0L) {
    random <- sbf_with_seed(ctrl$seed, lapply(seq_len(ctrl$n_starts), function(j) {
      if(g$spherical) return(feasible(rnorm(d)))
      if(!is.null(ctrl$lower)) return(feasible(runif(d,ctrl$lower,ctrl$upper)))
      if(is.finite(ctrl$radius)) {
        v <- rnorm(d)
        return(feasible(v/sbf_norm(v)*ctrl$radius*runif(1)^(1/d)))
      }
      stop('Random Euclidean starts require a compact box or radius.')
    }))
    initial <- c(initial,random)
  }
  if(!length(initial)) stop('Supply a warm start or random starts.')
  best <- NULL
  runs <- vector('list',length(initial))
  scale <- ctrl$solver_scale
  scaled_residual <- function(y,grad) {
    if(g$spherical) return(scale*sbf_norm(grad))
    sbf_norm(y-feasible(g$retract(y,-scale^2*grad)))/scale
  }
  stopping_status <- function(y) {
    dcenter <- sbf_distances(list(y),bank$centers,g)
    near <- if(g$spherical) 1e-7 else 1e-12
    singular <- any(dcenter<near) || (g$type=='sphere' && any(pi-dcenter<near)) ||
      (g$type=='shape_geodesic' && g$object_dim[2]==2L && any(abs(dcenter-pi/2)<near))
    if(singular) 'distance_singularity' else 'first_order_tolerance'
  }
  for(j in seq_along(initial)) {
    y <- initial[[j]]
    value <- sbf_objective(y,target,bank)
    history <- value
    status <- 'max_iter'
    for(iter in seq_len(ctrl$max_iter)) {
      grad <- sbf_objective(y,target,bank,gradient=TRUE)$gradient
      if(!is.null(scale)) {
        residual <- scaled_residual(y,grad)
        if(iter==1L) {
          initial_residual <- residual
          threshold <- max(1e-6,0.01*residual)
        }
        if(residual<=threshold) { status <- stopping_status(y); break }
      } else {
        mapped <- if(g$spherical) grad else y-feasible(g$retract(y,-grad))
        if(sbf_norm(mapped)<ctrl$tol) { status <- 'stationary_or_nonsmooth'; break }
      }
      step <- ctrl$step
      accepted <- FALSE
      while(step>=ctrl$min_step) {
        candidate <- tryCatch(feasible(g$retract(y,-step*grad)),error=function(e) NULL)
        if(!is.null(candidate) && all(is.finite(candidate))) {
          candidate_value <- sbf_objective(candidate,target,bank)
          valid <- tryCatch({
            obj <- g$decode(candidate)
            all(is.finite(obj)) && (!g$type %in% c('spd','cho_spd') ||
              min(eigen(sbf_sym(obj),symmetric=TRUE,only.values=TRUE)$values)>0)
          },error=function(e) FALSE)
          move <- sum((candidate-y)^2)
          decrease <- if(g$spherical) step*sum(grad^2) else move/step
          if(valid && move>0 && is.finite(candidate_value) &&
             candidate_value<=value-1e-4*decrease) { accepted <- TRUE; break }
        }
        step <- step/2
      }
      if(!accepted) { status <- 'line_search_stalled'; break }
      y <- candidate
      value <- candidate_value
      history <- c(history,value)
      if(sqrt(move)<ctrl$tol) { status <- 'small_step'; break }
    }
    runs[[j]] <- list(initial_value=history[1],value=value,trace=history,
                      iterations=length(history)-1L,status=status)
    if(!is.null(scale)) {
      residual <- scaled_residual(y,sbf_objective(y,target,bank,gradient=TRUE)$gradient)
      if(residual<=threshold) runs[[j]]$status <- stopping_status(y)
      runs[[j]]$initial_residual <- initial_residual
      runs[[j]]$final_residual <- residual
      runs[[j]]$stopping_threshold <- threshold
    }
    if(is.null(best) || value<best$value) best <- c(list(coord=y),runs[[j]])
  }
  grad <- sbf_objective(best$coord,target,bank,gradient=TRUE)$gradient
  mapped <- if(g$spherical) grad else best$coord-feasible(g$retract(best$coord,-grad))
  best$gradient_mapping <- sbf_norm(mapped)
  best$features <- as.numeric(sbf_features(list(best$coord),bank))
  best$response <- g$decode(best$coord)
  best$starts_run <- length(runs)
  best$random_starts <- ctrl$n_starts
  best$total_iterations <- sum(vapply(runs,function(z)z$iterations,integer(1)))
  best$runs <- runs
  best
}

sbf_better_gain <- function(gain,best) {
  gain > best + 8*.Machine$double.eps*max(abs(gain),abs(best))
}

# R reference backend also updates Q-dimensional sums incrementally.
sbf_scan <- function(x,F,min_leaf=5L,freq=1L,slope=NULL,backend=c('R','cpp')) {
  backend <- match.arg(backend); min_leaf <- sbf_positive_int(min_leaf,'min_leaf'); freq <- sbf_positive_int(freq,'freq')
  if(!is.matrix(F) || nrow(F)!=length(x) || ncol(F)<1 || any(!is.finite(F)) || any(!is.finite(x))) stop('Invalid split inputs.')
  if(!is.null(slope) && (length(slope)!=length(x)||any(!is.finite(slope)))) stop('Invalid line slopes.')
  if(backend=='cpp') {
    if(!exists('sbf_scan_cpp',mode='function')) stop('Call sbf_compile() first.')
    return(sbf_scan_cpp(x,F,min_leaf,freq,if(is.null(slope))numeric() else slope))
  }
  n <- length(x); total <- colSums(F); left_sum <- numeric(ncol(F)); nl <- 0L
  best <- list(cut=NA_real_,gain=-Inf); nc <- 0L
  score <- function(cut) {
    nc <<- nc+1L
    if((nc-1L)%%freq || nl<min_leaf || n-nl<min_leaf || !is.finite(cut)) return()
    delta <- left_sum/nl-(total-left_sum)/(n-nl)
    gain <- (nl/n)*((n-nl)/n)*mean(delta^2)
    # Keep the first candidate for roundoff-level ties in both backends.
    if(!is.finite(best$gain) || sbf_better_gain(gain,best$gain)) best <<- list(cut=cut,gain=gain)
  }
  if(is.null(slope)) {
    ord <- order(x); sorted <- x[ord]
    for(k in seq_len(max(0,n-1L))) {
      left_sum <- left_sum+F[ord[k],]; nl <- nl+1L
      if(sorted[k]<sorted[k+1L]) {
        cut <- sorted[k]/2+sorted[k+1L]/2
        if(cut<=sorted[k]) cut <- sorted[k+1L]
        score(cut)
      }
    }
  } else {
    left <- slope>0 | (slope==0 & x<0); nl <- sum(left)
    if(nl) left_sum <- colSums(F[left,,drop=FALSE])
    roots <- -x/slope; ids <- which(slope!=0 & is.finite(roots))
    ids <- ids[order(roots[ids])]; k <- 1L
    outside <- function(root,sign) {
      cut<-root+sign*max(1,abs(root)*.5)
      if(!is.finite(cut))cut<-sign*.Machine$double.xmax
      cut
    }
    if(length(ids))score(outside(roots[ids[1]],-1))
    while(k<=length(ids)) {
      end <- k
      while(end<length(ids) && roots[ids[end+1L]]==roots[ids[k]]) end <- end+1L
      for(j in ids[k:end]) {
        direction <- if(slope[j]>0) -1 else 1
        nl <- nl+direction; left_sum <- left_sum+direction*F[j,]
      }
      if(end<length(ids)) score(roots[ids[end]]/2+roots[ids[end+1L]]/2)
      k <- end+1L
    }
    if(length(ids))score(outside(roots[tail(ids,1)],1))
  }
  best
}
