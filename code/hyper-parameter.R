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
  pred_matrix <- pred_matrix / rowSums(pred_matrix)
  
  y_true <- as.matrix(fread(validate_file)[, paste0("Ch", 1:num_class), with = FALSE])
  epsilon <- 1e-15
  y_pred_clipped <- pmin(pmax(pred_matrix, epsilon), 1 - epsilon)
  loss <- -mean(rowSums(y_true * log(y_pred_clipped)))
  
  return(loss)
}


#====================================================================

tune_xgb <- function(
    eta_vals, max_depth_vals, subsample_vals,
    colsample_bytree_vals, grow_policy_vals, nrounds_vals,
    test_file, validate_file
) {
  best_loss <- Inf
  best_params <- NULL
  
  for (eta in eta_vals) {
    for (depth in max_depth_vals) {
      for (subsample in subsample_vals) {
        for (colsample in colsample_bytree_vals) {
          for (grow_policy in grow_policy_vals) {
            for (nrounds in nrounds_vals) {
              
              params <- list(
                objective = "multi:softprob",
                num_class = 4,
                eval_metric = "mlogloss",
                eta = eta,
                max_depth = depth,
                subsample = subsample,
                colsample_bytree = colsample,
                grow_policy = grow_policy,
                lambda = 1,
                alpha = 1,
                verbosity = 0
              )
              
              model <- xgb.train(
                params = params,
                data = dtrain,
                nrounds = nrounds
              )
              
              loss <- evaluate_log_loss(test_file, validate_file, model)
              cat(sprintf(
                "grow_policy = %-10s | nrounds = %3d | Log Loss: %.6f\n",
                grow_policy, nrounds, loss
              ))
              
              if (loss < best_loss) {
                best_loss <- loss
                best_params <- params
                best_params$nrounds <- nrounds
              }
            }
          }
        }
      }
    }
  }
  
  cat("\nBest Log Loss:", best_loss, "\n")
  print(best_params)
}



#=======================================================================

tune_xgb(
  eta_vals = 0.2,
  max_depth_vals = 3,
  subsample_vals = 0.7,
  colsample_bytree_vals = 0.5,
  grow_policy_vals = "depthwise",
  nrounds_vals = 200,
  test_file = "test.csv",
  validate_file = "validate.csv"
)


#=======================================================================

#================== FINAL MODEL TRAINING ==================

# Final best parameters
final_params <- list(
  objective = "multi:softprob",
  num_class = 4,
  eval_metric = "mlogloss",
  eta = 0.2,
  max_depth = 3,
  subsample = 0.7,
  colsample_bytree = 0.5,
  grow_policy = "depthwise",
  lambda = 1,
  alpha = 1,
  verbosity = 0
)

# Retrain model with full training set
final_model <- xgb.train(
  params = final_params,
  data = dtrain,
  nrounds = 200
)

#================== SUBMISSION PREDICTION ==================

# Load test set
test2024 <- fread("test2024.csv")
X_test2024 <- test2024[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4"), with = FALSE]

# Preprocess
X_test2024_numeric <- data.frame(lapply(X_test2024, function(col) {
  if (is.character(col) || is.factor(col)) as.numeric(as.factor(col)) else col
}))
X_test2024_matrix <- as.matrix(X_test2024_numeric)
dtest2024 <- xgb.DMatrix(data = X_test2024_matrix)

# Predict
pred_test2024 <- predict(final_model, newdata = dtest2024)
pred_matrix2024 <- matrix(pred_test2024, ncol = 4, byrow = TRUE)
pred_matrix2024 <- pred_matrix2024 / rowSums(pred_matrix2024)  # normalize

# Format and export
submission2024 <- data.table(
  No = test2024$No,
  Ch1 = pred_matrix2024[, 1],
  Ch2 = pred_matrix2024[, 2],
  Ch3 = pred_matrix2024[, 3],
  Ch4 = pred_matrix2024[, 4]
)

fwrite(submission2024, "URS_XGB.csv")
