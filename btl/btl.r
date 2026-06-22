# =====================================================================================
#   IMPORT LIBRARIES
# =====================================================================================
library(MASS)     # polr(), stepAIC()
library(caret)    # confusionMatrix()
library(dplyr)

# =====================================================================================
#   IMPORT DATA
# =====================================================================================
data <- read.csv("C:/XSTK/btl/llm_comparison_dataset.csv",
                 stringsAsFactors = TRUE)

# =====================================================================================
#   RENAME COLUMNS
# =====================================================================================
names(data) <- c("Model", "Provider", "ContextWindow", "Speed", "Latency",
                 "BenchmarkMMLU", "BenchmarkChatbot", "OpenSource",
                 "PricePerMillion", "TrainingSize", "ComputePower",
                 "EnergyEfficiency", "QualityRating", "SpeedRating", "PriceRating")

# =====================================================================================
#   CREATE TOTAL SCORE (same as OverallRating in VN report)
# =====================================================================================
data$TotalScore <- data$QualityRating + data$SpeedRating + data$PriceRating

# Remove old score columns
data <- data[, !(names(data) %in% c("QualityRating", "SpeedRating", "PriceRating"))]

# =====================================================================================
#   CREATE QUALITY LEVEL (Ordered factor)
# =====================================================================================
data$QualityLevel <- cut(
  data$TotalScore,
  breaks = c(4, 5, 7, 9),
  labels = c("Low", "Medium", "High"),
  ordered_result = TRUE
)

# =====================================================================================
#   REMOVE OUTLIERS (same logic in your preprocessing)
# =====================================================================================
numeric_cols <- sapply(data, is.numeric)

for (col in names(data)[numeric_cols]) {
  Q1 <- quantile(data[[col]], 0.25)
  Q3 <- quantile(data[[col]], 0.75)
  IQR <- Q3 - Q1
  lower <- Q1 - 1.5 * IQR
  upper <- Q3 + 1.5 * IQR
  data <- data[data[[col]] >= lower & data[[col]] <= upper, ]
}

# =====================================================================================
#   TRAIN / TEST SPLIT (70 / 30)
# =====================================================================================
set.seed(20)
sample_size <- floor(0.7 * nrow(data))
train_idx <- sample(seq_len(nrow(data)), size = sample_size)

train_data <- data[train_idx, ]
test_data  <- data[-train_idx, ]

# =====================================================================================
#   SCALE NUMERIC VARIABLES (same method as VN report)
# =====================================================================================
num_vars <- sapply(train_data, is.numeric)

train_data[num_vars] <- scale(train_data[num_vars])
test_data[num_vars]  <- scale(test_data[num_vars])

# Ensure ordered factor remains correct
train_data$QualityLevel <- factor(train_data$QualityLevel,
                                  levels=c("Low","Medium","High"),
                                  ordered=TRUE)
test_data$QualityLevel <- factor(test_data$QualityLevel,
                                 levels=c("Low","Medium","High"),
                                 ordered=TRUE)

# =====================================================================================
#   BUILD INITIAL POLR MODEL (Full Model)
# =====================================================================================
full_model <- polr(
  QualityLevel ~ Provider + ContextWindow + Speed + Latency +
    BenchmarkMMLU + BenchmarkChatbot + OpenSource + PricePerMillion +
    TrainingSize + ComputePower + EnergyEfficiency,
  data = train_data,
  Hess = TRUE
)

# =====================================================================================
#   BACKWARD ELIMINATION USING AIC
# =====================================================================================
step_model <- stepAIC(full_model, direction = "backward")

print("======== POLR Model After Backward Elimination ========")
print(summary(step_model))

# =====================================================================================
#   PREDICTION ON TEST DATA
# =====================================================================================
predictions <- predict(step_model, newdata = test_data)

# =====================================================================================
#   CONFUSION MATRIX
# =====================================================================================
conf_matrix <- confusionMatrix(predictions, test_data$QualityLevel)
print(conf_matrix)

# =====================================================================================
# END
# =====================================================================================
# ---------------------------
# 13. K-means clustering: Price vs Performance
# - prefer BenchmarkMMLU as performance variable; fallback to Speed
# ---------------------------
perf_var <- if("BenchmarkMMLU" %in% names(data)) "BenchmarkMMLU" else "Speed"
cost_var <- "PricePerMillion"
if(!(cost_var %in% names(data))) stop("PricePerMillion column not found. Edit cost_var or dataset.")

cat("Clustering on (performance, cost):", perf_var, ",", cost_var, "\n")
clus_df <- data[, c(perf_var, cost_var)]
clus_df <- na.omit(clus_df)   # remove any rows with NA in these two columns

# Scale for clustering
clus_scaled <- scale(clus_df)

# Optional: suggest k using elbow and silhouette (plots displayed in R)
fviz_nbclust(clus_scaled, kmeans, method = "wss") + ggtitle("Elbow: WSS")
fviz_nbclust(clus_scaled, kmeans, method = "silhouette") + ggtitle("Silhouette")

# Choose k (default 3). You can change to 2..5 after inspecting the plots.
k_choice <- 3
set.seed(20)
km <- kmeans(clus_scaled, centers = k_choice, nstart = 25)
clus_res <- cbind(clus_df, cluster = factor(km$cluster))

# Cluster centers in original scale
centers_orig <- aggregate(clus_df, by = list(cluster = km$cluster), FUN = mean)
cat("Cluster centers (original scale):\n"); print(centers_orig)

# Plot clusters
p <- ggplot(clus_res, aes_string(x = perf_var, y = cost_var, color = "cluster")) +
  geom_point(alpha = 0.8, size = 2) +
  geom_point(data = centers_orig, aes_string(x = perf_var, y = cost_var), color = "black", shape = 8, size = 4) +
  labs(title = paste0("K-means clusters (k=", k_choice, ")"), x = perf_var, y = cost_var) +
  theme_minimal()
print(p)

# Summarize cluster composition by QualityLevel (approx)
# We'll recompute clusters on full data rows that had no NA for clustering vars
full_clust_rows <- which(!is.na(data[[perf_var]]) & !is.na(data[[cost_var]]))
full_cluster_assign <- rep(NA, nrow(data))
full_cluster_assign[full_clust_rows] <- km$cluster
data$cluster <- factor(full_cluster_assign)

cat("QualityLevel distribution by cluster (approx):\n")
print(with(data[!is.na(data$cluster), ], table(cluster, QualityLevel)))

# Lấy hàng thuộc cluster 2 từ dữ liệu đã được dùng để clustering
idx <- !is.na(data$cluster) & data$cluster == 2

cat("Script finished successfully.\n")