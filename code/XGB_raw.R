install.packages("xgboost")
install.packages("data.table")
library(xgboost)
library(data.table)

df <- fread("train.csv")

df$label <- max.col(df[, .(Ch1, Ch2, Ch3, Ch4)]) - 1

X <- df[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4", "label"), with = FALSE]
y <- df$label

X_numeric <- data.frame(lapply(X, function(col) {
  if (is.character(col) || is.factor(col)) {
    as.numeric(as.factor(col))
  } else {
    col
  }
}))
X_matrix <- as.matrix(X_numeric)

dtrain <- xgb.DMatrix(data = X_matrix, label = y)

params <- list(
  objective = "multi:softprob",
  num_class = 4,
  eval_metric = "mlogloss",
  eta = 0.01,
  max_depth = 6,
  subsample = 0.9,
  colsample_bytree = 0.9,
  verbosity = 0
)

model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 100
)

#=======================================

evaluate_log_loss <- function(test_file, validate_file, model, num_class = 4) {
  library(data.table)
  
  test <- fread(test_file)
  X_test <- test[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4"), with = FALSE]
  X_test_numeric <- data.frame(lapply(X_test, function(col) {
    if (is.character(col) || is.factor(col)) as.numeric(as.factor(col)) else col
  }))
  X_test_matrix <- as.matrix(X_test_numeric)
  dtest <- xgb.DMatrix(data = X_test_matrix)
  
  pred <- predict(model, newdata = dtest)
  pred_matrix <- matrix(pred, ncol = num_class, byrow = TRUE)
  
  y_true <- as.matrix(fread(validate_file)[, paste0("Ch", 1:num_class), with = FALSE])
  epsilon <- 1e-15
  y_pred_clipped <- pmin(pmax(pred_matrix, epsilon), 1 - epsilon)
  loss <- -mean(rowSums(y_true * log(y_pred_clipped)))
  
  return(loss)
}


#====================================================================

evaluate_log_loss("testxgb1.csv", "validatexgb1.csv", model)

#=======================================

tune_xgb <- function(eta_vals, max_depth_vals, subsample_vals, test_file, validate_file) {
  best_loss <- Inf
  best_params <- NULL
  
  for (eta in eta_vals) {
    for (depth in max_depth_vals) {
      for (subsample in subsample_vals) {
        params <- list(
          objective = "multi:softprob",
          num_class = 4,
          eval_metric = "mlogloss",
          eta = eta,
          max_depth = depth,
          subsample = subsample,
          colsample_bytree = 0.9,
          verbosity = 0
        )
        
        model <- xgb.train(
          params = params,
          data = dtrain,
          nrounds = 100
        )
        
        loss <- evaluate_log_loss(test_file, validate_file, model)
        cat(sprintf("eta = %.3f | max_depth = %d | subsample = %.2f ==> Log Loss: %.6f\n", 
                    eta, depth, subsample, loss))
        
        if (loss < best_loss) {
          best_loss <- loss
          best_params <- params
        }
      }
    }
  }
  
  cat("\nBest Log Loss:", best_loss, "\n")
  print(best_params)
}


#=======================================================================

test <- fread("test.csv")
X_test <- test[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4"), with = FALSE]

X_test_numeric <- data.frame(lapply(X_test, function(col) {
  if (is.character(col) || is.factor(col)) {
    as.numeric(as.factor(col))
  } else {
    col
  }
}))
X_test_matrix <- as.matrix(X_test_numeric)
dtest <- xgb.DMatrix(data = X_test_matrix)

pred <- predict(model, newdata = dtest)
pred_matrix <- matrix(pred, ncol = 4, byrow = TRUE)

y_true <- as.matrix(fread("validate.csv")[, .(Ch1, Ch2, Ch3, Ch4)])
y_pred <- as.matrix(pred_matrix)

epsilon <- 1e-15
y_pred_clipped <- pmin(pmax(y_pred, epsilon), 1 - epsilon)

loss <- -mean(rowSums(y_true * log(y_pred_clipped)))

cat(sprintf("Log Loss on validation set: %.6f\n", loss))

#=================================================================

submission <- data.table(
  No = test$No,
  Ch1 = pred_matrix[, 1],
  Ch2 = pred_matrix[, 2],
  Ch3 = pred_matrix[, 3],
  Ch4 = pred_matrix[, 4]
)
fwrite(submission, "xgb_URS4.csv")

#================================================================

test2024 <- fread("test2024.csv")
X_test2024 <- test2024[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4"), with = FALSE]

X_test2024_numeric <- data.frame(lapply(X_test2024, function(col) {
  if (is.character(col) || is.factor(col)) {
    as.numeric(as.factor(col))
  } else {
    col
  }
}))
X_test2024_matrix <- as.matrix(X_test2024_numeric)
dtest2024 <- xgb.DMatrix(data = X_test2024_matrix)

pred_test2024 <- predict(model, newdata = dtest2024)
pred_matrix2024 <- matrix(pred_test2024, ncol = 4, byrow = TRUE)

submission2024 <- data.table(
  No = test2024$No,
  Ch1 = pred_matrix2024[, 1],
  Ch2 = pred_matrix2024[, 2],
  Ch3 = pred_matrix2024[, 3],
  Ch4 = pred_matrix2024[, 4]
)
fwrite(submission2024, "xgb_submission_URS2.csv")