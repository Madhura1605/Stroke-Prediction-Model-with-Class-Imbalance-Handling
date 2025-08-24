library(tidyverse)
library(ggplot2)
library(RANN)  # Faster KNN search
library(doParallel)  # For parallel processing

# ===============================
# Load cleaned dataset
# ===============================
df <- read.csv("D:\\SEM_4\\DS\\Project\\cleaned_cpdataset.csv")
df$stroke <- as.factor(df$stroke)

# ===============================
# Optimized ADASYN FUNCTION with Parallel Processing
# ===============================
ADASYN <- function(data, target_col, k = 5, beta = 1) {
  data[[target_col]] <- as.factor(data[[target_col]])
  
  # Identify minority and majority class
  class_counts <- table(data[[target_col]])
  minority_class <- names(which.min(class_counts))
  majority_class <- names(which.max(class_counts))
  
  minority_data <- data[data[[target_col]] == minority_class, ]
  majority_data <- data[data[[target_col]] == majority_class, ]
  
  # Keep only numeric features for KNN
  numeric_cols <- sapply(minority_data, is.numeric)
  minority_numeric <- minority_data[, numeric_cols]
  
  # Compute imbalance ratio & number of synthetic samples needed
  imbalance_ratio <- nrow(majority_data) / nrow(minority_data)
  G <- as.integer((imbalance_ratio - 1) * nrow(minority_data) * beta)
  
  if (G <= 0) {
    warning("No need to perform ADASYN, dataset is already balanced or beta is too small.")
    return(data)
  }
  
  # Get k-nearest neighbors (BallTree for speed)
  knn_indices <- nn2(minority_numeric, k = k)$nn.idx
  
  # Parallelized synthetic sample generation
  cl <- makeCluster(detectCores() - 1)  # Use all but one core
  registerDoParallel(cl)
  
  synthetic_samples <- foreach(i = 1:nrow(minority_data), .combine = rbind, .packages = c("RANN", "dplyr")) %dopar% {
    samples <- list()
    for (n in 1:floor(G / nrow(minority_data))) {
      neighbor_index <- sample(1:k, 1)
      neighbor <- minority_numeric[knn_indices[i, neighbor_index], ]
      original <- minority_numeric[i, ]
      
      # Generate synthetic point with Gaussian noise
      diff <- neighbor - original
      gap <- runif(1)
      noise <- rnorm(length(diff), mean = 0, sd = 0.01)
      synth_numeric <- original + gap * diff + noise
      
      # Handle categorical features probabilistically
      non_numeric_data <- minority_data[i, !numeric_cols, drop = FALSE]
      for (col in names(non_numeric_data)) {
        col_values <- minority_data[[col]]
        col_table <- table(col_values)
        
        if (length(col_table) == 1) {
          non_numeric_data[[col]] <- col_values[1]  # Single category, no randomness
        } else {
          non_numeric_data[[col]] <- sample(names(col_table), 1, prob = col_table / sum(col_table))
        }
      }
      
      synth_row <- cbind(synth_numeric, non_numeric_data)
      synth_row[[target_col]] <- minority_class
      
      samples[[length(samples) + 1]] <- synth_row
    }
    do.call(rbind, samples)
  }
  
  stopCluster(cl)
  
  # Combine original and synthetic data
  synthetic_data <- bind_rows(synthetic_samples)
  balanced_data <- rbind(data, synthetic_data)
  balanced_data[[target_col]] <- as.factor(balanced_data[[target_col]])
  
  return(balanced_data)
}

# ===============================
# Apply ADASYN
# ===============================
balanced_df <- ADASYN(df, "stroke", k = 5, beta = 0.5)  # Adjust beta to limit sample growth

# ===============================
# Save the balanced dataset
# ===============================
write.csv(balanced_df, "D:\\SEM_4\\DS\\Project\\balanced_cpdataset.csv", row.names = FALSE)

# ===============================
# Visualization: Side-by-side Class Distribution
# ===============================
df$source <- "Before Balancing"
balanced_df$source <- "After Balancing"

combined_df <- rbind(df, balanced_df)
combined_df$source <- factor(combined_df$source, levels = c("Before Balancing", "After Balancing"))

# Plot
ggplot(combined_df, aes(x = factor(stroke), fill = source)) +
  geom_bar(position = "dodge") +
  scale_fill_manual(values = c("Before Balancing" = "#FF6666", "After Balancing" = "#66CC99")) +
  labs(
    title = "Class Distribution Before and After ADASYN Balancing",
    x = "Stroke Class (0 = No Stroke, 1 = Stroke)",
    y = "Count",
    fill = "Dataset"
  ) +
  theme_minimal()
