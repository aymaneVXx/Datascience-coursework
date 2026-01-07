# Question 3 du TP Clustering 

# Chargement des bibliothèques nécessaires
install.packages(c("cluster.datasets", "dplyr", "cluster", "fpc", "class", "dbscan", "mclust", "ggplot2"))
library(cluster.datasets)
suppressMessages(library(dplyr))
library(cluster)
library(fpc)
library(class)
suppressMessages(library(dbscan))
suppressMessages(library(mclust))
library(ggplot2)

# Chargement et préparation des données
data(mammal.dentition)
summary(mammal.dentition)

mammal_data <- mammal.dentition[, -1]  # Ignorer la première colonne
head(mammal_data)

normalized_data <- scale(mammal_data)  # Normalisation des données

# Indiquer quel méthode fournit les meilleurs résultats 
#Paramètres pour le clustering
k_values <- 2:5  # Valeurs de k pour les méthodes de clustering
eps_values <- seq(0.1, 1, by = 0.1)
min_pts_values <- 1:5

# Initialisation pour stocker les résultats
results <- data.frame(Method = character(), k = integer(), Silhouette = numeric(), stringsAsFactors = FALSE)

# Clustering K-means
for (k in k_values) {
  kmeans_result <- kmeans(normalized_data, centers = k)
  silhouette_score <- mean(silhouette(kmeans_result$cluster, dist(normalized_data))[, 3])
  results <- rbind(results, data.frame(Method = "K-means", k = k, Silhouette = silhouette_score))
}

# Clustering K-medoids
for (k in k_values) {
  kmed_result <- pam(normalized_data, k)
  silhouette_score <- mean(silhouette(kmed_result$clustering, dist(normalized_data))[, 3])
  results <- rbind(results, data.frame(Method = "K-medoids", k = k, Silhouette = silhouette_score))
}

# Clustering Hiérarchique
for (k in k_values) {
  hclust_result <- hclust(dist(normalized_data), method = "ward.D2")
  cutree_result <- cutree(hclust_result, k = k)
  silhouette_score <- mean(silhouette(cutree_result, dist(normalized_data))[, 3])
  results <- rbind(results, data.frame(Method = "Hierarchical", k = k, Silhouette = silhouette_score))
}

# Clustering Agglomeratif
for (k in k_values) {
  agnes_result <- agnes(normalized_data, method = "ward")
  cutree_result <- cutree(agnes_result, k = k)
  silhouette_score <- mean(silhouette(cutree_result, dist(normalized_data))[, 3])
  results <- rbind(results, data.frame(Method = "Agglomerative", k = k, Silhouette = silhouette_score))
}

# DBSCAN
for (eps in eps_values) {
  for (min_pts in min_pts_values) {
    dbscan_result <- dbscan(normalized_data, eps = eps, MinPts = min_pts)
    if (length(unique(dbscan_result$cluster)) > 1) {
      silhouette_score <- mean(silhouette(dbscan_result$cluster, dist(normalized_data))[, 3], na.rm = TRUE)
      results <- rbind(results, data.frame(Method = "DBSCAN", k = NA, Silhouette = silhouette_score))
    }
  }
}

# Gaussian Mixture Model (GMM)
for (k in k_values) {
  gmm_result <- Mclust(normalized_data, G = k)
  silhouette_score <- mean(silhouette(gmm_result$classification, dist(normalized_data))[, 3])
  results <- rbind(results, data.frame(Method = "GMM", k = k, Silhouette = silhouette_score))
}

# Affichage des résultats
print(results)

# Choix du meilleur k dans knn:
# Charger les classes manuelles
manual_classes <- read.csv("md_classes.csv", sep = ";")

# Filtrer les classes avec plus d'une observation
filtered_classes <- manual_classes %>%
  group_by(zoo.class) %>%
  filter(n() > 1) %>%
  ungroup()

# Vérifiez les dimensions et le contenu
print(dim(filtered_classes))
print(head(filtered_classes))

# Division en apprentissage et test
set.seed(42)
train_index <- sample(1:nrow(filtered_classes), size = 0.7 * nrow(filtered_classes))

# Préparation des données pour le k-NN
train_data <- filtered_classes[train_index, sapply(filtered_classes, is.numeric)]
test_data <- filtered_classes[-train_index, sapply(filtered_classes, is.numeric)]
train_labels <- filtered_classes[train_index, "zoo.class", drop = TRUE]
test_labels <- filtered_classes[-train_index, "zoo.class", drop = TRUE]

# Vérifiez la correspondance des tailles
print(dim(train_data))
print(length(train_labels))

# Évaluation pour différentes valeurs de k
accuracy_results <- data.frame(k = integer(), Accuracy = numeric(), stringsAsFactors = FALSE)
for (k in 1:10) {
  knn_result <- knn(train = train_data, test = test_data, cl = train_labels, k = k)
  accuracy <- sum(knn_result == test_labels) / length(test_labels)
  accuracy_results <- rbind(accuracy_results, data.frame(k = k, Accuracy = accuracy))
}

# Meilleur k
best_k <- accuracy_results[which.max(accuracy_results$Accuracy), "k"]
print(paste("Meilleur k pour k-NN :", best_k))
print(accuracy_results)
