# Libraries
library(ggplot2)

# Part 1: Generation of data for both cases

# Case 1: Isotropic cloud in ℝ^3 (3 independent standardized Gaussian variables)
set.seed(123)
n <- 900
X_isotrope <- matrix(rnorm(3 * n), ncol = 3)
X_isotrope <- X_isotrope / sqrt(rowSums(X_isotrope^2)) # Normalization for isotropy

# Case 2: Non-isotropic cloud in ℝ^3 (correlation between variables)
x_non_isotrope <- sort(rnorm(n))
y_non_isotrope <- rnorm(n)
z_non_isotrope <- rnorm(n) + atan2(x_non_isotrope, y_non_isotrope)
X_non_isotrope <- cbind(x_non_isotrope, y_non_isotrope, z_non_isotrope)

# Assign column names to the original data
colnames(X_non_isotrope) <- c("x", "y", "z")

# Part 2: PCA in ℝ^p (variable space) for both cases

# Centered and scaled PCA on ℝ^p for isotropic case
pca_isotrope <- prcomp(X_isotrope, center = TRUE, scale. = TRUE)
# Centered and scaled PCA on ℝ^p for non-isotropic case
pca_non_isotrope <- prcomp(X_non_isotrope, center = TRUE, scale. = TRUE)

# Part 3: PCA in ℝ^n (individual space) for both cases

# PCA on ℝ^n for isotropic case
pca_isotrope_n <- prcomp(t(X_isotrope), center = TRUE, scale. = TRUE)
# PCA on ℝ^n for non-isotropic case
pca_non_isotrope_n <- prcomp(t(X_non_isotrope), center = TRUE, scale. = TRUE)

# Part 4: Comparison of explained variances in both spaces for each case

# Calculation of explained variances
var_explained_isotrope_p <- cumsum(pca_isotrope$sdev^2) / sum(pca_isotrope$sdev^2)
var_explained_non_isotrope_p <- cumsum(pca_non_isotrope$sdev^2) / sum(pca_non_isotrope$sdev^2)
var_explained_isotrope_n <- cumsum(pca_isotrope_n$sdev^2) / sum(pca_isotrope_n$sdev^2)
var_explained_non_isotrope_n <- cumsum(pca_non_isotrope_n$sdev^2) / sum(pca_non_isotrope_n$sdev^2)

# Part 5: Validation of results - Visualization of the effect of dimension

# Create a dataframe for plotting
df <- data.frame(
  Dimension = rep(1:3, 2),
  Variance_Expliquee = c(var_explained_isotrope_p[1:3], var_explained_non_isotrope_p[1:3]),
  Type = rep(c("Isotrope", "Non isotrope"), each = 3)
)

# Plot
ggplot(df, aes(x = Dimension, y = Variance_Expliquee, color = Type)) +
  geom_point() +
  geom_line() +
  labs(title = "Effect of dimension on reduction (Isotropic and Non-isotropic cases)",
       x = "Number of principal components",
       y = "Proportion of explained variance")

# Part 6: Projection of additional points (without recalculating PCA)

# Case 1: Projection of new isotropic points into the reduced space
new_points_isotrope <- matrix(rnorm(6), ncol = 3)
new_points_isotrope <- new_points_isotrope / sqrt(rowSums(new_points_isotrope^2))
projection_isotrope <- predict(pca_isotrope, new_points_isotrope)

# Case 2: Projection of new non-isotropic points into the reduced space
x_new_non_isotrope <- sort(rnorm(6))
y_new_non_isotrope <- rnorm(6)
z_new_non_isotrope <- rnorm(6) + atan2(x_new_non_isotrope, y_new_non_isotrope)
new_points_non_isotrope <- cbind(x_new_non_isotrope, y_new_non_isotrope, z_new_non_isotrope)

# Assign column names to the new data
colnames(new_points_non_isotrope) <- c("x", "y", "z")

# Projection
projection_non_isotrope <- predict(pca_non_isotrope, new_points_non_isotrope)

# Display the projections
print("Projection of new isotropic points into the reduced space:")
print(projection_isotrope)

print("Projection of new non-isotropic points into the reduced space:")
print(projection_non_isotrope)
