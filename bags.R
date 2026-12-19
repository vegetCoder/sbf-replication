source("R/load.R")
n <- 1516L
bags <- t(vapply(1:100, function(b) sbf_with_seed(sbf_seed(20261120,20,b),
                  sample.int(n,n,replace=TRUE))-1L,integer(n)))
dir.create("inputs",showWarnings=FALSE)
write.table(bags,"inputs/bags.csv",sep=",",row.names=FALSE,col.names=FALSE)
