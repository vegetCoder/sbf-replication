# Source this file once. Only Rcpp compilation needs a compiler; R fallback works without it.
.sbf_loader_file <- NULL
for (.sbf_frame in sys.frames()) if(!is.null(.sbf_frame$ofile)) .sbf_loader_file <- .sbf_frame$ofile
if (is.null(.sbf_loader_file)) stop('Use source(".../load.R") to load this project.')
.sbf_root <- dirname(normalizePath(.sbf_loader_file, winslash='/'))
for (.sbf_file in c('geometry.R','features.R','solver.R','forest.R')) {
  .sbf_path <- file.path(.sbf_root,'R',.sbf_file)
  if (file.exists(.sbf_path)) sys.source(.sbf_path,envir=environment())
}
sbf_compile <- function(cache_dir=file.path(.sbf_root,'.rcpp-cache'), rebuild=FALSE) {
  for (pkg in c('Rcpp','RcppArmadillo'))
    if (!requireNamespace(pkg,quietly=TRUE)) stop('Install ',pkg,' or use backend="R".')
  dir.create(cache_dir,recursive=TRUE,showWarnings=FALSE)
  Rcpp::sourceCpp(file.path(.sbf_root,'src','core.cpp'),cacheDir=cache_dir,
                  rebuild=rebuild,env=environment(sbf_compile))
  invisible(TRUE)
}

# A local worker pool can be reused for tree construction and new predictions.
sbf_cluster <- function(workers,backend=c('cpp','R'),cache_dir=file.path(.sbf_root,'.rcpp-cache')) {
  workers <- sbf_positive_int(workers,'workers')
  backend <- match.arg(backend)
  if(backend=='cpp') {
    sbf_compile(cache_dir)
    cache_dir <- normalizePath(cache_dir)
  }
  pool <- parallel::makePSOCKcluster(workers)
  tryCatch(parallel::clusterCall(pool,function(loader,backend,cache) {
    source(loader,local=.GlobalEnv)
    if(backend=='cpp') sbf_compile(cache)
    TRUE
  },file.path(.sbf_root,'load.R'),backend,cache_dir),
  error=function(e) {parallel::stopCluster(pool);stop(e)})
  pool
}
rm(.sbf_loader_file,.sbf_file,.sbf_path,.sbf_frame)
