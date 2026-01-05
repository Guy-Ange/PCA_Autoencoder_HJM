# -*- coding: utf-8 -*-
"""
Projet ACT109 - Modélisation des Taux d'Intérêt (Vasicek& HJM)
Auteur : Guy Ange GROGUHE

Ce script analyse une base de données de structure par terme des taux d'intérêt.
Il implémente :
1. Une lecture de données réelles de taux sur plusieurs maturités.
2. Une calibration du modèle de Vasicek pour les taux courts.
3. Une analyse en Composantes Principales (ACP) pour le modèle HJM.
4. Un test de stabilité temporelle des facteurs du modèle.
5. Une analyse de la structure de donnée avec un auto-encodeur en comparaison avec PCA pour le modèle HJM.

"""

# =============================================================================
# 0. BIBLIOTHEQUES UTILES
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

import tensorflow as tf
from keras.models import Model
from keras.layers import Input, Dense
from keras.optimizers import Adam



# =============================================================================
# 1. FONCTION TELECHARGEMENT ET VISUALISATION DES DONNEES
# =============================================================================

def lire_donnees():
    

# Définition des séries de taux d'intérêt du Trésor américain (US Treasury Yields).
# Ce dictionnaire mappe le label souhaité (clé, ex: "1Y") au code de série FRED (valeur, ex: "DGS1").
    maturities = {
        "1M": "DGS1MO", # Taux à 1 mois
        "3M": "DGS3MO", # Taux à 3 mois
        "6M": "DGS6MO", # Taux à 6 mois
        "1Y": "DGS1",   # Taux à 1 an
        "2Y": "DGS2",   # Taux à 2 ans
        "5Y": "DGS5",   # Taux à 5 ans
        "10Y": "DGS10", # Taux à 10 ans
        "30Y": "DGS30"  # Taux à 30 ans
    }

    curve = pd.DataFrame() # Initialisation d'un DataFrame vide qui servira à stocker et à fusionner toutes les séries téléchargées.

    # Boucle principale pour itérer sur chaque maturité définie dans le dictionnaire 'maturities'.
    # 'label' prendra les valeurs comme "1M", "3M", etc.
    # 'code' prendra les valeurs comme "DGS1MO", "DGS3MO", etc.
    for label, code in maturities.items():
        # Construction de l'URL de téléchargement direct pour le fichier CSV de la série FRED correspondante.
        # On utilise une f-string pour insérer dynamiquement le code de la série.
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}" 
        
        # Lecture du fichier CSV directement depuis l'URL et création d'un DataFrame temporaire (df).
        df = pd.read_csv(url,skiprows=10, na_values='.') 
        
        # Renommage des colonnes du DataFrame temporaire.
        # La première colonne (date) est nommée "date", la seconde (valeur du taux) est nommée selon le 'label' (ex: "1Y").
        df.columns = ["date", label]
        
        # Conversion de la colonne "date" en format datetime de Pandas pour assurer un bon traitement temporel.
        df["date"] = pd.to_datetime(df["date"])
        
        # Définition de la colonne "date" comme index du DataFrame.
        # Ceci est crucial pour permettre la fusion basée sur les dates.
        df.set_index("date", inplace=True) 
        
        # Fusion du DataFrame temporaire (df) avec le DataFrame principal (curve).
        # 'how="outer"' garantit que toutes les dates de la nouvelle série sont conservées,
        # créant des NaN pour les dates manquantes dans d'autres séries, assurant l'alignement temporel correct.
        curve = curve.join(df, how="outer") 

    curve = curve / 100 # les données etant en %, on les transforme en DECIMALE

    curve = curve.loc["2021-01-01":] # on prend les données après la crise du COVID

    #---------Visualisation des taux-----------------------------------------

    curve.plot(title="Courbe des taux US post-COVID")
    plt.ylabel("Taux (Decimal)")
    plt.show()

    return curve



# =============================================================================
# 2. FONCTIONS UTILITAIRES & PRÉPARATION
# =============================================================================

def nettoyer_donnees(df):
    """
    Prépare le DataFrame pour l'analyse.
    - Vérifie que l'index est bien temporel.
    - Trie par date.
    - Gère les valeurs manquantes (interpolation linéaire).
    """
    df_clean = df.copy()
    
    # Conversion de l'index en datetime si ce n'est pas déjà le cas
    if not isinstance(df_clean.index, pd.DatetimeIndex):
        try:
            # On suppose que la date est dans l'index ou la première colonne
            df_clean.index = pd.to_datetime(df_clean.index)
        except Exception:
            pass # Si échec, on continue (peut-être déjà indexé)
            
    df_clean = df_clean.sort_index()
    
    # Interpolation pour combler les trous éventuels dans les données de marché
    df_clean = df_clean.interpolate(method='linear', limit_direction='both')

    df_clean = df_clean.dropna(how="any") # on supprime les degats eventuelles de l'interpolation
    
    return df_clean

def calculer_variations(df):
    """
    Calcule les variations absolues des taux : r(t+1) - r(t).
    Nécessaire pour l'approche HJM (modélisation des chocs).
    """
    return df.diff().dropna() # faire la difference (ligne[i] - ligne[i-1]) et supprime NAN(1re ligne)


# =============================================================================
# 3. MODELE VASICEK (Calibration par Régression)
# =============================================================================

def calibrer_vasicek(serie_taux_court, dt=1/252):
    """
    Calibre le modèle de Vasicek : dr = k(theta - r)dt + sigma*dW
    Via une régression linéaire discrète : r(t+1) - r(t) = alpha + beta*r(t) + epsilon
    
    Paramètres :
        serie_taux_court : pd.Series des taux courts (ex: maturité 1 an)
        dt : pas de temps (1/252 pour données journalières)
    """
    X = serie_taux_court.values[:-1].reshape(-1, 1) # r(t)
    Y = np.diff(serie_taux_court.values)            # r(t+1) - r(t)
    
    reg = LinearRegression().fit(X, Y)
    
    beta = reg.coef_[0]
    alpha = reg.intercept_
    resid = Y - reg.predict(X)
    
    # Identification des paramètres actuariels
    # beta = -k * dt  => k = -beta / dt
    # alpha = k * theta * dt => theta = alpha / (k * dt) = alpha / -beta
    
    k = -beta / dt
    theta = -alpha / beta if abs(beta) > 1e-9 else 0
    sigma = np.std(resid) / np.sqrt(dt)
    
    return {"k": k, "theta": theta, "sigma": sigma}



# =============================================================================
# 4. MODELE HJM (Heath-Jarrow-Morton) & STATISTIQUES (PCA)
# =============================================================================

def calibrer_hjm_pca(data_diff, n_components=3):
    """
    Implémentation Statistique : Analyse en Composantes Principales (ACP).
    Extrait les facteurs principaux guidant la déformation de la courbe des taux.
    
    Retourne : l'objet PCA ajusté.
    """
    pca = PCA(n_components=n_components)
    pca.fit(data_diff)
    return pca

def test_stabilite_temporelle(df):
    """
    Divise l'historique en deux parties pour tester la stabilité du modèle.
    Compare le premier facteur principal (Niveau) entre les deux périodes.
    
    Retourne : Score de stabilité (Corrélation, entre -1 et 1).
    """
    # Coupure à 80% de l'historique pour simuler "l'année précédente" vs "maintenant"
    n = len(df)
    cut_idx = int(n * 0.8)
    
    df_train = df.iloc[:cut_idx]
    df_full = df
    
    # Calcul des variations
    diff_train = calculer_variations(df_train)
    diff_full = calculer_variations(df_full)
    
    if len(diff_train) < 10: # Sécurité si trop peu de données
        return 0.0

    # Calibration sur les deux périodes
    pca_train = calibrer_hjm_pca(diff_train)
    pca_full = calibrer_hjm_pca(diff_full)
    
    # Comparaison du 1er vecteur propre (le facteur "Level")
    # On utilise le produit scalaire (dot product) des vecteurs unitaires
    v1 = pca_train.components_[0]
    v2 = pca_full.components_[0]
    
    # Score proche de 1 (ou -1 car le signe est arbitraire en PCA) = Stable
    score = np.abs(np.dot(v1, v2))
    
    return score


# =============================================================================
# 5. MODELE HJM & DEEP LEARNING (Auto-Encodeur)
# =============================================================================

def calibrer_hjm_autoencoder(data_levels, n_components=3, epochs=100, batch_size=32, test_size=0.2):
    """
    Implémentation Deep Learning : Auto-Encodeur (AE) sur les variations des taux.
    Évaluation de la généralisation sur un ensemble de test chronologique.
    """

    # 0. VARIATIONS (stationnarisation)
    data_diff = calculer_variations(data_levels)

    
    # 1. SÉPARATION DES DONNÉES (Chronologique)
    n = len(data_diff)
    train_size = int(n * (1 - test_size))
    
    X_train = data_diff.iloc[:train_size]
    X_test = data_diff.iloc[train_size:]
    
    # 2. PRÉPARATION et NORMALISATION (Base sur X_train)

    input_dim = data_diff.shape[1] # nombre d'entrée 
    
    mean_data = X_train.mean()
    std_data = X_train.std()
    
    X_train_scaled = (X_train - mean_data) / std_data
    X_test_scaled = (X_test - mean_data) / std_data 
    
    # Calcul de la variance totale des données de TEST pour l'évaluation
     
    total_variance_test = np.sum(np.var(X_test_scaled.values, axis=0))# somme de variance par maturité
    
    # 3. DÉFINITION DE L'ARCHITECTURE
    input_layer = Input(shape=(input_dim,), name='input_layer')
    encoded = Dense(6, activation='tanh', name='hidden_encoder')(input_layer) 
    factor_layer = Dense(n_components, activation='linear', name='latent_factors')(encoded)
    decoded = Dense(6, activation='tanh', name='hidden_decoder')(factor_layer)
    output_layer = Dense(input_dim, activation='linear', name='output_layer')(decoded)
    
    autoencoder = Model(inputs=input_layer, outputs=output_layer)
    autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    
    print(f"\n[Autoencoder] Entraînement sur {len(X_train)} observations. Test sur {len(X_test)} observations.")
    
    # 4. ENTRAÎNEMENT
    autoencoder.fit(
        X_train_scaled, 
        X_train_scaled, 
        epochs=epochs, 
        batch_size=batch_size,
        shuffle=False,  # pour la stabilité temporelle
        verbose=0 
    )
    
    # 5. ÉVALUATION sur l'ensemble de TEST
    test_mse = autoencoder.evaluate(X_test_scaled, X_test_scaled, verbose=0)
    final_rmse_test = np.sqrt(test_mse)
    variance_capture_test = 1.0 - (test_mse / total_variance_test)
    
    # 6. EXTRACTION DES FACTEURS (sur l'ensemble COMPLET pour la visualisation)
    
    encoder = Model(inputs=input_layer, outputs=factor_layer)

    # Standardiser les données pour le reseau et calcule des facteurs
    data_diff_scaled = (data_diff - mean_data) / std_data
    factors = encoder.predict(data_diff_scaled)

    # --- AJOUTER LA NORMALISATION DES FACTEURS ---
    # Calculer la moyenne et l'écart-type des facteurs 
    mean_factors = factors.mean(axis=0)
    std_factors = factors.std(axis=0)

    # Standardiser les facteurs
    factors_normalized = (factors - mean_factors) / std_factors
    # ---------------------------------------------
    
    return final_rmse_test, variance_capture_test, factors_normalized, data_diff_scaled



# =============================================================================
# 6. FONCTION PRINCIPALE: ANALYSER
# =============================================================================

def analyser(df):
    """
    Fonction principale requise.
    Analyse une base de données de taux d'intérêt (Yield Curve).
    
    Paramètre : df (pd.DataFrame)
                Index : Dates
                Colonnes : Maturités (ex: '1Y', '2Y', '10Y'...)
    .
    """
    print("--- Démarrage de l'analyse Actuarielle ---")
    
    # 1. ----------Nettoyage et Préparation--------------------------------------------

    df_clean = nettoyer_donnees(df)
    data_diff = calculer_variations(df_clean)

    # 2.------Modèle Vasicek (sur la colonne de taux la plus courte)-----------------------

    col_court = df_clean.columns[0] # On prend la première maturité disponible
    try:
        params = calibrer_vasicek(df_clean[col_court])
        print(f"\n[Vasicek] Calibration sur le taux court ({col_court}) :")
        print(f"  - Vitesse retour moyenne (k) : {params['k']:.4f}")
        print(f"  - Cible long terme (theta)   : {params['theta']:.2%}")
        print(f"  - Volatilité (sigma)         : {params['sigma']:.2%}")
    except Exception as e:
        print(f"\n[Vasicek] Erreur de calibration : {e}")
    
    # 3.----------Analyse HJM (PCA)----------------------------------------------------

    print(f"Données chargées : {df_clean.shape[0]} dates, {df_clean.shape[1]} maturités.")
    pca = calibrer_hjm_pca(data_diff)
    
    var_exp = pca.explained_variance_ratio_
    total_var = np.sum(var_exp) * 100
    
    print("\n[HJM] Analyse en Composantes Principales (Facteurs de la Nappe) :")

    print(f"  - Facteur 1 (Niveau)   : {var_exp[0]:.2%} de variance")
    print(f"  - Facteur 2 (Pente)    : {var_exp[1]:.2%} de variance")
    print(f"  - Facteur 3 (Courbure) : {var_exp[2]:.2%} de variance")
    print(f"  > Total expliqué       : {total_var:.2f}%")

    ## 3.1.VISUALISATION DES RÉSULTATS:Projection des variations des taux sur les deux premiers facteurs

    components = pca.transform(data_diff)
    pca_df = pd.DataFrame(data=components[:, 0:2],
                          columns=['Composante 1', 'Composante 2'])

    plt.figure(figsize=(10, 6))
    plt.scatter(pca_df['Composante 1'], pca_df['Composante 2'], alpha=0.5, color='blue')
    plt.title("Projection des données sur les deux premières composantes principales")
    plt.xlabel(f"Composante 1 (Niveau) - Variance: {var_exp[0]:.2%}")
    plt.ylabel(f"Composante 2 (Pente) - Variance: {var_exp[1]:.2%}")
    plt.grid(True)
    plt.show() 
    
    
    ## 3.2.ANALYSE DE LA VARIANCE EXPLIQUÉE:Affiche la proportion de variance expliquée par chaque composante

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(pca.explained_variance_ratio_)+1),
             np.cumsum(pca.explained_variance_ratio_), marker='o')
    plt.title("Variance expliquée cumulée par l'ACP")
    plt.xlabel("Nombre de composantes principales")
    plt.ylabel("Variance expliquée cumulée")
    plt.grid(True)
    plt.show()

    
    ## 3.3.Test de Stabilité (Objectif : voir si l'ajout de données change le modèle)

    stabilite = test_stabilite_temporelle(df_clean)
    print(f"\n[Stabilité] Score de robustesse temporelle (0-1) : {stabilite:.4f}")
    if stabilite > 0.95:
        print("  > Conclusion : Le modèle est très stable dans le temps.")
    else:
        print("  > Conclusion : Attention, instabilité structurelle détectée.")

    
    # 4. ----------Modèle HJM (Auto-Encodeur, Approche Non-Linéaire)--------------------
    
    try:
        rmse_test, var_capture_test, ae_factors, data_diff_scaled = calibrer_hjm_autoencoder(df_clean, n_components=3, epochs=100)
        
        print("\n[HJM/Auto-encodeur] Calibration (Approche Deep Learning) :")
        print(f" - Erreur de Reconstruction (RMSE) sur TEST : {rmse_test:.6f}")
        print(f" - Variance Capturée par 3 facteurs sur TEST : {var_capture_test:.2%}")

        # 2. Recalibration PCA sur les NIVEAUX des taux
        pca_diff = PCA(n_components=3)
        pca_diff.fit(data_diff_scaled)
        pca_diff_factors = pca_diff.transform(data_diff_scaled)
        pca_f1 = pca_diff_factors[:, 0]
        
        # --- Trouver le Facteur AE le plus corrélé au PCA F1 (Facteur de Niveau) ---
        
        # Calculer la corrélation absolue entre PCA F1 et chaque facteur AE
        # On utilise ae_factors qui est normalisé (moyenne 0, std 1)
        correlations = [np.abs(np.corrcoef(pca_f1, ae_factors[:, k])[0, 1]) for k in range(3)]
        best_factor_index = np.argmax(correlations)
        best_correlation = correlations[best_factor_index]
        
        # 3.1. Préparer le facteur AE à tracer
        ae_f_best = ae_factors[:, best_factor_index]
        
        # 3.2. Ajustement du signe pour l'alignement visuel (appliqué au meilleur facteur trouvé)
        # L'ajustement ne devrait plus être nécessaire si la corrélation est déjà très haute (proche de 1)
        # mais on garde la logique de signe pour une superposition parfaite.
        if np.corrcoef(pca_f1, ae_f_best)[0, 1] < 0:
            ae_f_best = -ae_f_best 
            
        print(f"Alignement : AE Facteur {best_factor_index + 1} sélectionné (Corrélation abs : {best_correlation:.4f})")
        
        # 4. Tracé de la Comparaison
        plt.figure(figsize=(12, 7))
        
        date_diff = data_diff.index
        # Tracé du Facteur PCA
        plt.plot(date_diff, pca_f1, 
                    label=f'PCA Facteur 1  - Var Expliquée: {pca_diff.explained_variance_ratio_[0]:.2%}', 
                    color='red', 
                    linestyle='--')
                    
        # Tracé du MEILLEUR Facteur AE trouvé (normalisé)
        plt.plot(date_diff, ae_f_best, 
                    label=f'AE Facteur {best_factor_index + 1} (Niveau) - Reconstruction non-linéaire', 
                    color='blue')
                    
        plt.title("Comparaison du Facteur de Niveau : PCA Linéaire vs Auto-Encodeur Non-Linéaire")
        plt.xlabel("Date")
        plt.ylabel("Valeur du Facteur (Normalisé)")
        plt.legend()
        plt.grid(True)
        plt.show()

        print("\n--- Analyse terminée ---")

    except Exception as e:
        print(f"\n[HJM - Autoencoder] Erreur : {e}")
    

   
    



# =============================================================================
# 7. BLOC D'EXÉCUTION (MAIN)
# =============================================================================

if __name__ == "__main__":

    # Ce bloc permet d'exécuter le script directement comme demandé.

    df = lire_donnees()

    analyser(df)
            