out <- "inputs"
n <- 200L
examples <- 1:3
generate <- function(example, n, p) {
  x <- matrix(runif(n*p), n, p)
  x2 <- x[,2]
  high <- x[,1] >= .5
  sigma <- ifelse(high,.8,.2)
  if (example == 1L) {
    mu <- sd <- numeric(n)
    for (i in seq_len(n)) {
      error <- rnorm(2L)
      mu[i] <- rnorm(1L,2*x[i,3]-x[i,4],.2)+.2*error[1]
      b <- x2[i]
      sd[i] <- if (!high[i]) rgamma(1L,shape=b^2/2,rate=2*b) else rgamma(1L,shape=2*b^2,rate=b/2)

    }
    y <- cbind(mu,sd)
    return(list(x=x,y=y))
  } else if (example == 2L) {
    delta <- .2+(x[,3]+x[,4])+sigma*rnorm(n)
    rho <- 1+x2
    y <- t(vapply(seq_len(n), function(i) {
      A <- diag(delta[i],3)
      A[upper.tri(A)] <- rho[i]
      Y <- t(A)%*%A
      Y <- (Y+t(Y))/2+diag(1e-6,3L)
      L <- t(chol(Y))
      c(L[2,1],L[3,1],L[3,2],log(diag(L)))
    },numeric(6)))
  } else {
    v <- (cbind(x[,3],x2+x[,4]) + sigma*matrix(rnorm(n*2),n,2))/2
    radius <- sqrt(rowSums(v^2))
    sinc <- rep(1,n)
    nz <- radius>0
    sinc[nz] <- sin(radius[nz])/radius[nz]
    y <- cbind(cos(radius),v*sinc)
    stopifnot(max(abs(rowSums(y*y)-1))<1e-12)
  }
  list(x=x,y=y)
}
export <- function(data, f) {
  writeBin(as.double(data$x), f, endian="little")
  writeBin(as.double(data$y), f, endian="little")
}
dir.create(out,recursive=TRUE,showWarnings=FALSE)
for (p in c(20L, 50L)) for (r in 1:100) {
  case <- sprintf("p%d_r%03d", p, r)
  for (example in examples) {
    folder <- file.path(out, paste0("e", example), case)
    dir.create(folder, recursive=TRUE, showWarnings=FALSE)
    dest <- file.path(folder, "data.bin")
    if (file.exists(dest)) next
    seed <- 1180000L + 1000L*p + r + (example-1L)*3000000L
    set.seed(seed)
    train <- generate(example,n,p)
    set.seed(seed+1000000L)
    bags <- replicate(100L, sample.int(n,n,replace=TRUE))
    f <- file(paste0(dest,".tmp"),"wb")
    export(train,f)

    writeBin(as.integer(bags),f,endian="little")
    close(f)
    stopifnot(file.rename(paste0(dest,".tmp"),dest))
  }
}

dir.create("inputs", showWarnings=FALSE)
for (e in 1:3) for (r in 1:100) {
  path <- sprintf("inputs/e%d_r%03d.bin", e, r)
  if (file.exists(path)) next
  seed <- 20261206L + 10000L*e + r
  set.seed(seed)
  train <- generate(e, 240, 20)
  set.seed(seed+1000000L)
  test <- generate(e, 600, 20)
  f <- file(paste0(path,".tmp"), "wb")
  for (x in list(train$x, train$y, test$x, test$y)) {
    stopifnot(all(is.finite(x)))
    writeBin(as.double(x), f, endian="little")
  }
  close(f)
  stopifnot(file.rename(paste0(path,".tmp"), path))
}
