# Fit-level, tree-level and path-level streams separate candidate generation
# from reference draws. The top-level fit restores the user's RNG state.
sbf_seed <- function(seed,...) {
  z<-as.double(seed)+1
  for(k in c(...))z<-(z*1664525+as.double(k)+1013904223)%%2147483646
  as.integer(z)
}
sbf_with_seed <- function(seed,expr) {
  present<-exists('.Random.seed',envir=.GlobalEnv,inherits=FALSE)
  if(present)old<-get('.Random.seed',envir=.GlobalEnv)
  on.exit(if(present)assign('.Random.seed',old,envir=.GlobalEnv) else if(exists('.Random.seed',envir=.GlobalEnv,inherits=FALSE))rm('.Random.seed',envir=.GlobalEnv))
  set.seed(seed);force(expr)
}

# Normalize response storage to a list without changing observation multiplicity.
sbf_objects <- function(x) {
  if(is.list(x) && !is.data.frame(x)) return(x)
  if(length(dim(x))==3L) return(lapply(seq_len(dim(x)[3]),function(i)matrix(x[,,i],dim(x)[1],dim(x)[2])))
  if(is.matrix(x)) return(lapply(seq_len(nrow(x)),function(i)as.numeric(x[i,])))
  if(is.numeric(x) && is.null(dim(x))) return(as.list(x))
  stop('Use a numeric vector, rows of a numeric matrix, a list of objects, or a 3D landmark/SPD array.')
}
sbf_columns <- function(X) {
  if(is.matrix(X)) {
    out <- lapply(seq_len(ncol(X)),function(j)X[,j]);names(out)<-colnames(X);X<-out
  } else if(is.data.frame(X)) X <- as.list(X)
  if(!is.list(X) || !length(X)) stop('X must be a matrix/data.frame or a list of predictor columns.')
  if(is.null(names(X))) names(X)<-paste0('X',seq_along(X))
  if(any(!nzchar(names(X))) || anyDuplicated(names(X))) stop('Predictor names must be unique and nonempty.')
  X
}
# Validate scalar or metric predictors, retaining their training geometry.
sbf_prepare_x <- function(X,metric_x=NULL,existing=NULL) {
  X <- sbf_columns(X); p <- length(X)
  if(!is.null(existing)) {
    if(length(existing)!=p || !setequal(names(X),names(existing))) stop('newdata predictor names differ from training data.')
    X <- X[names(existing)]
  }
  if(is.null(metric_x)) metric_x <- rep('euclidean',p)
  if(length(metric_x)!=p) stop('metric_x must have one geometry per predictor.')
  prepared <- specs <- vector('list',p); names(specs)<-names(prepared)<-names(X)
  sizes <- integer(p)
  for(j in seq_len(p)) {
    scalar <- if(is.null(existing)) is.numeric(X[[j]])&&is.null(dim(X[[j]])) else existing[[j]]$scalar
    if(scalar) {
      if(!is.numeric(X[[j]]) || !is.null(dim(X[[j]])) || any(!is.finite(X[[j]]))) stop('Scalar predictors must be finite numeric vectors; encode categories explicitly.')
      prepared[[j]] <- as.numeric(X[[j]]); specs[[j]] <- list(scalar=TRUE)
    } else {
      objs <- sbf_objects(X[[j]])
      if(!length(objs)) stop('Empty geometric predictor.')
      geom <- if(is.null(existing)) sbf_geometry(metric_x[j],objs[[1]]) else existing[[j]]$geometry
      prepared[[j]] <- lapply(objs,geom$encode);specs[[j]] <- list(scalar=FALSE,geometry=geom)
    }
    sizes[j] <- length(prepared[[j]])
  }
  if(length(unique(sizes))!=1L) stop('Predictor columns have different sample counts.')
  list(data=prepared,specs=specs,n=sizes[1])
}
# Nonnegative gain from child means of one common feature bank.
sbf_gain <- function(F,left) {
  p <- mean(left)
  if(p<=0 || p>=1) return(-Inf)
  p*(1-p)*mean((colMeans(F[left,,drop=FALSE])-colMeans(F[!left,,drop=FALSE]))^2)
}

# Public fit entry: all leaves and the outer aggregate use sbf_solve().
# Q_split/Q_pred count sampled ordered pairs; neither is capped by leaf size.
fit_sbf <- function(X,Y,metric_y='euclidean',metric_x=NULL,
                    ntrees=100L,mtry=NULL,min_leaf=5L,max_depth=10L,min_gain=1e-10,
                    h=1,Q_split=256L,Q_pred=256L,ref_size=128L,reference=NULL,
                    pair_mode=c('sampled','complete'),sampling=c('bootstrap','subsample'),
                    sample_fraction=1,freq=1L,kernel_landmarks=32L,kernel_directions=4L,
                    kernel_scale=1,solver_control=list(),
                    split_rule=c('sigmoid','hard'),h_pred=h,
                    reference_policy=c('forest','tree','node_global','node_local'),
                    backend=c('cpp','R'),seed=1L,cluster=NULL) {
  pair_mode<-match.arg(pair_mode);sampling<-match.arg(sampling);backend<-match.arg(backend)
  split_rule<-match.arg(split_rule);reference_policy<-match.arg(reference_policy)
  if(!is.null(reference)&&reference_policy %in% c('tree','node_local'))stop('External references require forest or node_global policy.')
  ntrees<-sbf_positive_int(ntrees,'ntrees');min_leaf<-sbf_positive_int(min_leaf,'min_leaf')
  if(length(max_depth)!=1L||!is.finite(max_depth)||max_depth<0||max_depth!=floor(max_depth))stop('Invalid max_depth.')
  max_depth<-as.integer(max_depth);freq<-sbf_positive_int(freq,'freq')
  kernel_landmarks<-sbf_positive_int(kernel_landmarks,'kernel_landmarks')
  kernel_directions<-sbf_positive_int(kernel_directions,'kernel_directions')
  ref_size<-sbf_positive_int(ref_size,'ref_size');Q_split<-sbf_positive_int(Q_split,'Q_split');Q_pred<-sbf_positive_int(Q_pred,'Q_pred')
  solver_control <- sbf_solver_control(solver_control)
  if(length(min_gain)!=1||!is.finite(min_gain)||min_gain<0)stop('min_gain must be nonnegative.')
  if(length(sample_fraction)!=1||!is.finite(sample_fraction)||sample_fraction<=0||sample_fraction>1)stop('sample_fraction must lie in (0,1].')
  if(length(kernel_scale)!=1||!is.finite(kernel_scale)||kernel_scale<=0)stop('kernel_scale must be positive.')
  if(length(seed)!=1 || !is.finite(seed) || seed!=floor(seed) || seed<0 || seed>.Machine$integer.max) stop('Invalid seed.')
  px <- sbf_prepare_x(X,metric_x);Xc<-px$data;p<-length(Xc);n<-px$n
  Y <- sbf_objects(Y)
  if(!n || length(Y)!=n)stop('X and Y must have the same positive sample count.')
  geometry<-sbf_geometry(metric_y,Y[[1]])
  encode_y <- function(y) {
    coord <- geometry$encode(y)
    if(metric_y=='shape_geodesic') coord <- sbf_shape_frame(coord,geometry$object_dim)
    coord
  }
  # Warm starts, references and seeded restarts now share one coordinate frame.
  yc<-lapply(Y,encode_y)
  # A fixed user-supplied domain matches the population theory. The fallback
  # below is a compact, training-derived computational domain.
  if(!geometry$spherical && is.null(solver_control$lower) && !is.finite(solver_control$radius)) {
    a<-do.call(rbind,yc)
    solver_control$lower<-apply(a,2,min);solver_control$upper<-apply(a,2,max)
    if(metric_y=='distribution') {
      solver_control$lower<-rep(min(a),geometry$dim)
      solver_control$upper<-rep(max(a),geometry$dim)
    }
  }
  if(is.null(mtry))mtry<-max(1L,floor(sqrt(p)))
  mtry<-sbf_positive_int(mtry,'mtry');if(mtry>p)stop('mtry exceeds predictor count.')
  if(backend=='cpp' && !exists('sbf_scan_cpp',mode='function'))sbf_compile()
  rng_exists<-exists('.Random.seed',envir=.GlobalEnv,inherits=FALSE)
  if(rng_exists) old_rng<-get('.Random.seed',envir=.GlobalEnv)
  on.exit(if(rng_exists)assign('.Random.seed',old_rng,envir=.GlobalEnv) else if(exists('.Random.seed',envir=.GlobalEnv,inherits=FALSE))rm('.Random.seed',envir=.GlobalEnv),add=TRUE)
  set.seed(sbf_seed(seed,10))
  ref_ids<-NULL
  if(is.null(reference)) {
    # r <= n concerns this root reference subset, not any child count.
    ref_ids<-if(ref_size>=n)seq_len(n) else sample.int(n,ref_size)
    refs<-yc[ref_ids]
  } else refs<-lapply(sbf_objects(reference),encode_y)
  split_bank_count<-0L;feature_values<-0
  make_bank<-function(local_refs,key) {
    split_bank_count<<-split_bank_count+1L
    sbf_with_seed(key,sbf_bank(local_refs,geometry,h,Q_split,pair_mode,kind=split_rule))
  }
  make_features<-function(objects,bank) {
    f<-sbf_features(objects,bank,backend);feature_values<<-feature_values+length(f);f
  }
  bank_split<-if(reference_policy=='forest')make_bank(refs,sbf_seed(seed,11)) else NULL
  Fsplit<-if(reference_policy=='forest')make_features(yc,bank_split) else NULL
  bank_pred<-sbf_with_seed(sbf_seed(seed,12),sbf_bank(refs,geometry,h_pred,Q_pred,pair_mode))
  bank_pred$backend<-backend;Fpred<-sbf_features(yc,bank_pred,backend)
  importance<-numeric(p);names(importance)<-names(Xc)
  sample_n<-max(1L,as.integer(floor(n*sample_fraction)))
  build_tree <- function(inbag_ids,b) {
    nodes<-list();tree_F<-Fsplit;tree_bank<-bank_split
    if(reference_policy=='tree') {
      pool<-unique(inbag_ids)
      tr_ids<-sbf_with_seed(sbf_seed(seed,21,b),pool[sample.int(length(pool),min(ref_size,length(pool)))])
      tree_bank<-make_bank(yc[tr_ids],sbf_seed(seed,22,b));tree_F<-make_features(yc,tree_bank)
    }
    grow <- function(ids,depth,path=1) {
      set.seed(sbf_seed(seed,40,b,path))
      node_id<-length(nodes)+1L;nodes[[node_id]]<<-list(leaf=TRUE)
      count<-length(ids);best<-NULL;best_gain<-min_gain
      if(depth<max_depth && count>=2L*min_leaf) {
        if(reference_policy %in% c('node_global','node_local')) {
          local_refs<-refs
          if(reference_policy=='node_local') {
            pool<-unique(ids)
            local_ids<-sbf_with_seed(sbf_seed(seed,31,b,path),pool[sample.int(length(pool),min(ref_size,length(pool)))])
            local_refs<-yc[local_ids]
          }
          node_bank<-make_bank(local_refs,sbf_seed(seed,32,b,path));f<-make_features(yc[ids],node_bank)
        } else f<-tree_F[ids,,drop=FALSE]
        for(j in sample.int(p,mtry)) {
          if(px$specs[[j]]$scalar) {
            vals<-Xc[[j]][ids];sc<-sbf_scan(vals,f,min_leaf,freq,backend=backend)
            if(is.finite(sc$gain) && sc$gain>min_gain) {
              left<-vals<sc$cut;gain<-sbf_gain(f,left)
              if(min(sum(left),sum(!left))>=min_leaf && gain>min_gain &&
                 (is.null(best) || sbf_better_gain(gain,best_gain))) {
                best_gain<-gain;best<-list(feature=j,kind='numeric',cut=sc$cut,left=left)
              }
            }
          } else {
            possible<-unique(ids);take<-sample.int(length(possible),min(kernel_landmarks,length(possible)))
            landmarks<-Xc[[j]][possible[take]];k<-length(landmarks)
            kmat<-exp(-sbf_distances(Xc[[j]][ids],landmarks,px$specs[[j]]$geometry,backend)/kernel_scale)
            base<-rep(1/k,k);intercept<-as.numeric(kmat%*%base)
            for(direction in seq_len(kernel_directions)) {
              r<-rnorm(k+1L);r<-r/sbf_norm(r)
              slopes<-as.numeric(kmat%*%r[seq_len(k)]+r[k+1L])
              sc<-sbf_scan(intercept,f,min_leaf,freq,slope=slopes,backend=backend)
              if(!is.finite(sc$gain)||sc$gain<=min_gain)next
              coef<-base+sc$cut*r[seq_len(k)];bias<-sc$cut*r[k+1L]
              # Use exactly the saved prediction rule, rather than event-count labels.
              vals<-as.numeric(kmat%*%coef+bias);left<-vals<0
              gain<-sbf_gain(f,left)
              if(min(sum(left),sum(!left))>=min_leaf && gain>min_gain &&
                 (is.null(best) || sbf_better_gain(gain,best_gain))) {
                best_gain<-gain;best<-list(feature=j,kind='kernel_line',centers=landmarks,
                                  coef=coef,bias=bias,kernel_scale=kernel_scale,left=left)
              }
            }
          }
        }
      }
      if(is.null(best)) {
        # Repeated bootstrap occurrences contribute repeatedly to the centroid.
        target<-colMeans(Fpred[ids,,drop=FALSE])
        initial<-Reduce('+',yc[ids])/count
        if(geometry$spherical && sbf_norm(initial)<1e-8)initial<-yc[[ids[1]]]
        control<-solver_control;control$seed<-sbf_seed(seed,75,b,path)
        solution<-sbf_solve(target,bank_pred,starts=list(initial),control=control)
        nodes[[node_id]]<<-list(leaf=TRUE,depth=depth,n=count,indices=ids,
          coord=solution$coord,response=solution$response,features=solution$features,
          objective=solution$value,gradient_mapping=solution$gradient_mapping,
          solver_status=solution$status,solver_iterations=solution$iterations,
          solver_starts=solution$starts_run,solver_trace=solution$trace)
        if(!is.null(solver_control$solver_scale))
          nodes[[node_id]]$solver_runs <<- lapply(solution$runs,function(run) run[names(run)!='trace'])
      } else {
        left_ids<-ids[best$left];right_ids<-ids[!best$left];best$left<-NULL
        importance[best$feature]<<-importance[best$feature]+count/sample_n*best_gain/ntrees
        nodes[[node_id]]<<-c(list(leaf=FALSE,depth=depth,n=count,gain=best_gain),best)
        left_child<-grow(left_ids,depth+1L,path*2);right_child<-grow(right_ids,depth+1L,path*2+1)
        nodes[[node_id]]$left<<-left_child;nodes[[node_id]]$right<<-right_child
      }
      node_id
    }
    grow(inbag_ids,0L)
    inbag<-tabulate(inbag_ids,nbins=n)
    list(nodes=nodes,inbag=inbag,oob=which(inbag==0))
  }
  build_from_seed<-function(b) {
    ids<-sbf_with_seed(sbf_seed(seed,20,b),sample.int(n,sample_n,replace=sampling=='bootstrap'))
    build_tree(ids,b)
  }
  if(is.null(cluster)) {
    trees<-lapply(seq_len(ntrees),build_from_seed)
  } else {
    pieces<-parallel::parLapply(cluster,seq_len(ntrees),function(b) {
      before_banks<-split_bank_count;before_features<-feature_values
      tree<-build_from_seed(b)
      list(tree=tree,banks=split_bank_count-before_banks,features=feature_values-before_features)
    })
    trees<-lapply(pieces,'[[','tree')
    split_bank_count<-split_bank_count+sum(vapply(pieces,'[[',0L,'banks'))
    feature_values<-feature_values+sum(vapply(pieces,'[[',0.0,'features'))
    # Replay the same preorder additions as the serial split-gain accumulation.
    for(tree in trees) for(nd in tree$nodes) if(!nd$leaf) {
      j<-nd$feature
      importance[j]<-importance[j]+nd$n/sample_n*nd$gain/ntrees
    }
  }
  structure(list(version='0.3.0',trees=trees,geometry=geometry,x_specs=px$specs,
     prediction_bank=bank_pred,
     importance=importance,solver='continuous_gradient',solver_control=solver_control,
     metadata=list(n=n,p=p,seed=seed,h=h,h_pred=h_pred,split_rule=split_rule,reference_policy=reference_policy,
       split_bank_count=split_bank_count,split_feature_values=feature_values,pair_mode=pair_mode,
       Q_split=if(is.null(bank_split))Q_split else bank_split$Q,Q_pred=bank_pred$Q,
       split_pairs=bank_split$pairs,reference_ids=ref_ids,reference_source=if(is.null(reference))'training' else 'external',
       sampling=sampling,sample_fraction=sample_fraction,min_leaf=min_leaf,max_depth=max_depth,
       mtry=mtry,min_gain=min_gain,freq=freq,backend=backend,
       oob_note='Inbag/OOB indices only; no strict OOB risk is claimed. Shared references may use OOB responses.')),
     class='sbf_model')
}

# Reuse exactly the predicate saved during split selection.
sbf_route_tree <- function(tree,Xc,specs,n) {
  ids<-integer(n)
  route <- function(node_id,rows) {
    if(!length(rows))return()
    nd<-tree$nodes[[node_id]]
    if(nd$leaf) {ids[rows]<<-node_id;return()}
    j<-nd$feature
    if(nd$kind=='numeric')left<-Xc[[j]][rows]<nd$cut else {
      kmat<-exp(-sbf_distances(Xc[[j]][rows],nd$centers,specs[[j]]$geometry)/nd$kernel_scale)
      left<-as.numeric(kmat%*%nd$coef+nd$bias)<0
    }
    route(nd$left,rows[left]);route(nd$right,rows[!left])
  }
  route(1L,seq_len(n));ids
}
# Two-stage prediction: terminal objects first, then one continuous aggregate.
predict.sbf_model <- function(object,newdata,type=c('response','tree','leaf','details'),...,cluster=NULL) {
  type<-match.arg(type);px<-sbf_prepare_x(newdata,existing=object$x_specs);n<-px$n
  B<-length(object$trees)
  leaves<-matrix(unlist(lapply(object$trees,sbf_route_tree,Xc=px$data,specs=object$x_specs,n=n)),n,B)
  if(type=='leaf')return(leaves)
  query_nodes<-function(i)lapply(seq_len(B),function(b)object$trees[[b]]$nodes[[leaves[i,b]]])
  if(type=='tree')return(lapply(seq_len(n),function(i)lapply(query_nodes(i),function(nd)nd$response)))
  keys<-apply(leaves,1L,paste,collapse='/')
  first<-which(!duplicated(keys))
  inputs<-lapply(first,function(i) {
    nodes<-query_nodes(i)
    target<-Reduce('+',lapply(nodes,function(nd)nd$features))/B
    # Aggregate features of predicted objects, not the raw leaf centroids.
    coords <- lapply(nodes,function(nd)nd$coord)
    if(object$geometry$type=='shape_geodesic')
      coords <- lapply(coords,sbf_shape_frame,dims=object$geometry$object_dim)
    initial<-Reduce('+',coords)/B
    if(object$geometry$spherical) {
      if(sbf_norm(initial)<1e-8)initial<-coords[[1]] else initial<-initial/sbf_norm(initial)
    }
    # The leaf tuple fixes the restart seed, independently of query ordering.
    key<-vapply(nodes,function(nd)sum(nd$indices*(seq_along(nd$indices)+1)),numeric(1))
    list(target=target,initial=initial,seed=sbf_seed(object$metadata$seed,76,key))
  })
  if(is.null(cluster)) {
    solves<-lapply(inputs,sbf_aggregate_query,bank=object$prediction_bank,control=object$solver_control)
  } else {
    solves<-parallel::parLapply(cluster,inputs,sbf_aggregate_query,bank=object$prediction_bank,control=object$solver_control)
  }
  answers<-solves[match(keys,keys[first])]
  if(type=='details')return(answers)
  responses<-lapply(answers,function(a)a$response)
  if(object$geometry$type=='euclidean' && object$geometry$dim==1) return(unlist(responses,use.names=FALSE))
  responses
}
sbf_aggregate_query <- function(input,bank,control) {
  control$seed<-input$seed
  solution<-sbf_solve(input$target,bank,starts=list(input$initial),control=control)
  solution$target<-input$target
  solution
}
print.sbf_model <- function(x,...) {
  cat('Sigmoid ball forest:',length(x$trees),'trees;',x$metadata$n,'training observations\n')
  cat('Response:',x$geometry$type,'| pairs:',x$metadata$Q_split,'split,',x$metadata$Q_pred,'prediction\n')
  cat('Solver:',x$solver,'| two-stage leaf-prediction aggregation\n')
  cat('Split references:',x$metadata$reference_policy,'| split rule:',x$metadata$split_rule,'\n')
  invisible(x)
}

# Report both squared metric error and the model's fixed feature loss.
sbf_evaluate <- function(model,newdata,Y) {
  observed<-sbf_objects(Y);predicted<-sbf_objects(predict(model,newdata))
  if(!length(observed)||length(observed)!=length(predicted))stop('Evaluation size mismatch.')
  a<-lapply(observed,model$geometry$encode);b<-lapply(predicted,model$geometry$encode)
  fa<-sbf_features(a,model$prediction_bank);fb<-sbf_features(b,model$prediction_bank)
  list(n=length(a),sigmoid_loss=mean((fa-fb)^2)/2,
       squared_distance=mean(vapply(seq_along(a),function(i)model$geometry$distance(a[[i]],b[[i]])^2,numeric(1))))
}
