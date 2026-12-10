library(keras)
library(data.table)
library(reticulate)

# ========== Load Data ==========
df <- fread("train.csv")
df$label <- max.col(df[, .(Ch1, Ch2, Ch3, Ch4)]) - 1
X <- df[, !c("No", "Case", "Task", "Ch1", "Ch2", "Ch3", "Ch4", "label"), with = FALSE]
y <- to_categorical(df$label, num_classes = 4)

X_numeric <- data.frame(lapply(X, function(col) {
  if (is.character(col) || is.factor(col)) as.numeric(as.factor(col)) else col
}))
X_numeric[is.na(X_numeric)] <- 0

safe_scale <- function(mat) {
  means <- apply(mat, 2, mean)
  sds <- apply(mat, 2, sd)
  sds[sds == 0] <- 1
  scale(mat, center = means, scale = sds)
}
X_matrix <- safe_scale(as.matrix(X_numeric))

# ========== Tuning Function ==========
tune_nn <- function(lr_vals, initializer_vals, l2_vals) {
  best_logloss <- Inf
  best_config <- NULL
  
  for (lr in lr_vals) {
    for (init in initializer_vals) {
      for (l2reg in l2_vals) {
        
        cat(sprintf("\nTrying: LR=%.5f | Init=%s | L2=%.0e\n", lr, init, l2reg))
        
        model <- keras_model_sequential() %>%
          layer_dense(units = 128, activation = "elu",
                      kernel_initializer = init,
                      kernel_regularizer = regularizer_l2(l2reg),
                      input_shape = ncol(X_matrix)) %>%
          layer_batch_normalization() %>%
          layer_dropout(rate = 0.4) %>%
          
          layer_dense(units = 64, activation = "elu",
                      kernel_initializer = init,
                      kernel_regularizer = regularizer_l2(l2reg)) %>%
          layer_batch_normalization() %>%
          layer_dropout(rate = 0.3) %>%
          
          layer_dense(units = 32, activation = "elu",
                      kernel_initializer = init,
                      kernel_regularizer = regularizer_l2(l2reg)) %>%
          layer_dropout(rate = 0.1) %>%
          
          layer_dense(units = 4, activation = "softmax")
        
        absl <- import("absl.logging", delay_load = TRUE)
        absl$set_verbosity("error")
        
        model %>% compile(
          loss = "categorical_crossentropy",
          optimizer = optimizer_adam(learning_rate = lr),
          metrics = "accuracy"
        )
        
        history <- model %>% fit(
          x = X_matrix,
          y = y,
          epochs = 70,
          batch_size = 32,
          validation_split = 0.2,
          verbose = 0,
          callbacks = list(callback_early_stopping(patience = 10, restore_best_weights = TRUE))
        )
        
        logloss <- min(history$metrics$val_loss)
        cat(sprintf("Validation Log Loss: %.6f\n", logloss))
        
        if (logloss < best_logloss) {
          best_logloss <- logloss
          best_config <- list(
            learning_rate = lr,
            initializer = init,
            l2 = l2reg,
            logloss = logloss
          )
        }
      }
    }
  }
  
  cat("\n=== Best Configuration ===\n")
  print(best_config)
}

# ========== Run the tuner ==========
tune_nn(
  lr_vals = c(1e-3, 5e-4, 1e-4),
  initializer_vals = c("he_normal", "glorot_uniform", "lecun_normal"),
  l2_vals = c(0, 1e-5, 1e-6)
)
