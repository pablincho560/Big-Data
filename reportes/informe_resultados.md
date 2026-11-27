# Resultados de esta ejecución (backend: numpy, 10 semillas)

Entrenamiento: `20K_fanin200cycle200`. Prueba: los demás escenarios.

## 1. Variables más discriminantes (Cliff's delta, escenario de entrenamiento)

| variable | mediana_fraude | mediana_no_fraude | cliffs_delta | magnitud | p_ajustado_BH | es_variable_de_fuga |
|---|---|---|---|---|---|---|
| n_montos_pequenos | 1.000 | 0.000 | 0.686 | grande | 0.000 | True |
| prop_montos_pequenos | 0.071 | 0.000 | 0.686 | grande | 0.000 | True |
| n_duplicados_colapsados | 1.000 | 0.000 | 0.596 | grande | 0.000 | True |
| min_envio | 92.405 | 154.930 | -0.566 | grande | 1.16e-103 | True |
| diversidad_destino | 1.000 | 1.000 | -0.309 | pequeña | 0.000 | False |
| n_envios | 7.000 | 6.000 | 0.291 | pequeña | 9.93e-29 | False |
| n_tx | 14.000 | 12.000 | 0.286 | pequeña | 1.42e-27 | False |
| intensidad_relativa | 0.056 | 0.049 | 0.281 | pequeña | 1.16e-26 | False |
| dias_activos | 13.000 | 11.000 | 0.254 | pequeña | 3.08e-22 | False |
| contrapartes_destino | 7.000 | 6.000 | 0.223 | pequeña | 2.01e-17 | False |
| ciclos_4 | 0.000 | 0.000 | 0.207 | pequeña | 2.59e-29 | False |
| pico_relativo_dia | 0.007 | 0.005 | 0.206 | pequeña | 5.37e-15 | False |
| min_recepcion | 134.785 | 154.770 | -0.196 | pequeña | 1.13e-13 | True |
| suma_envios | 2364.570 | 2031.125 | 0.193 | pequeña | 2.48e-13 | False |
| media_envio | 327.972 | 349.571 | -0.187 | pequeña | 1.25e-12 | False |

## 2. Red densa vs. regresión logística (media de las semillas)

| experimento | conjunto | red_media | red_sd | log_media | log_sd | dif_media_red_menos_log | dif_IC95_inf | dif_IC95_sup | p_wilcoxon | semillas_donde_red_gana |
|---|---|---|---|---|---|---|---|---|---|---|
| con_variables_de_fuga | 20K_cycle200 | 0.936 | 0.006 | 0.941 | 0.002 | -0.005 | -0.008 | -0.001 | 0.020 | 2 |
| con_variables_de_fuga | 20K_fanin200 | 0.896 | 0.004 | 0.895 | 0.002 | 8.83e-04 | -0.001 | 0.003 | 0.193 | 8 |
| sin_variables_de_fuga | 20K_cycle200 | 0.213 | 0.012 | 0.212 | 0.006 | 8.13e-04 | -0.007 | 0.008 | 0.846 | 3 |
| sin_variables_de_fuga | 20K_fanin200 | 0.603 | 0.004 | 0.572 | 0.007 | 0.031 | 0.025 | 0.037 | 0.002 | 10 |

## 3. Caída de PR-AUC al quitar las variables de fuga

| modelo | conjunto | pr_auc_con_fuga | pr_auc_sin_fuga | caida | p_wilcoxon |
|---|---|---|---|---|---|
| logistica | 20K_cycle200 | 0.941 | 0.212 | 0.729 | 0.002 |
| logistica | 20K_fanin200 | 0.895 | 0.572 | 0.323 | 0.002 |
| red_densa | 20K_cycle200 | 0.936 | 0.213 | 0.723 | 0.002 |
| red_densa | 20K_fanin200 | 0.896 | 0.603 | 0.293 | 0.002 |

## 4. Intervalos bootstrap (95 %)

| experimento | conjunto | cantidad | estimado | IC95_inf | IC95_sup | IC_excluye_cero |
|---|---|---|---|---|---|---|
| con_variables_de_fuga | 20K_cycle200 | PR-AUC red | 0.935 | 0.897 | 0.966 | False |
| con_variables_de_fuga | 20K_cycle200 | PR-AUC logística | 0.938 | 0.902 | 0.969 | False |
| con_variables_de_fuga | 20K_cycle200 | PR-AUC diferencia (red - log) | -0.003 | -0.012 | 0.005 | False |
| con_variables_de_fuga | 20K_cycle200 | Recall@top5% red | 0.941 | 0.898 | 0.976 | False |
| con_variables_de_fuga | 20K_cycle200 | Recall@top5% logística | 0.941 | 0.898 | 0.976 | False |
| con_variables_de_fuga | 20K_cycle200 | Recall@top5% diferencia (red - log) | 0.000 | 0.000 | 0.000 | False |
| con_variables_de_fuga | 20K_fanin200 | PR-AUC red | 0.898 | 0.872 | 0.921 | False |
| con_variables_de_fuga | 20K_fanin200 | PR-AUC logística | 0.895 | 0.869 | 0.920 | False |
| con_variables_de_fuga | 20K_fanin200 | PR-AUC diferencia (red - log) | 0.002 | -0.003 | 0.008 | False |
| con_variables_de_fuga | 20K_fanin200 | Recall@top5% red | 0.744 | 0.690 | 0.798 | False |
| con_variables_de_fuga | 20K_fanin200 | Recall@top5% logística | 0.740 | 0.688 | 0.792 | False |
| con_variables_de_fuga | 20K_fanin200 | Recall@top5% diferencia (red - log) | 0.003 | -6.05e-05 | 0.013 | False |
| sin_variables_de_fuga | 20K_cycle200 | PR-AUC red | 0.226 | 0.178 | 0.282 | False |
| sin_variables_de_fuga | 20K_cycle200 | PR-AUC logística | 0.215 | 0.166 | 0.268 | False |
| sin_variables_de_fuga | 20K_cycle200 | PR-AUC diferencia (red - log) | 0.012 | -0.019 | 0.040 | False |
| sin_variables_de_fuga | 20K_cycle200 | Recall@top5% red | 0.507 | 0.425 | 0.579 | False |
| sin_variables_de_fuga | 20K_cycle200 | Recall@top5% logística | 0.468 | 0.391 | 0.549 | False |
| sin_variables_de_fuga | 20K_cycle200 | Recall@top5% diferencia (red - log) | 0.039 | -0.033 | 0.113 | False |
| sin_variables_de_fuga | 20K_fanin200 | PR-AUC red | 0.598 | 0.543 | 0.646 | False |
| sin_variables_de_fuga | 20K_fanin200 | PR-AUC logística | 0.574 | 0.522 | 0.621 | False |
| sin_variables_de_fuga | 20K_fanin200 | PR-AUC diferencia (red - log) | 0.025 | -0.002 | 0.052 | False |
| sin_variables_de_fuga | 20K_fanin200 | Recall@top5% red | 0.556 | 0.509 | 0.601 | False |
| sin_variables_de_fuga | 20K_fanin200 | Recall@top5% logística | 0.534 | 0.492 | 0.575 | False |
| sin_variables_de_fuga | 20K_fanin200 | Recall@top5% diferencia (red - log) | 0.022 | 0.000 | 0.049 | False |

## 5. McNemar

| experimento | conjunto | red_acierta_log_falla | log_acierta_red_falla | p_mcnemar_exacto |
|---|---|---|---|---|
| con_variables_de_fuga | 20K_cycle200 | 8 | 7 | 1.000 |
| con_variables_de_fuga | 20K_fanin200 | 12 | 7 | 0.359 |
| sin_variables_de_fuga | 20K_cycle200 | 108 | 28 | 2.78e-12 |
| sin_variables_de_fuga | 20K_fanin200 | 77 | 11 | 2.40e-13 |

## 6. Calibración

| experimento | conjunto | modelo | brier | ECE | prevalencia | prob_media_predicha |
|---|---|---|---|---|---|---|
| con_variables_de_fuga | 20K_cycle200 | logistica | 0.020 | 0.089 | 0.023 | 0.111 |
| con_variables_de_fuga | 20K_cycle200 | red_densa | 0.019 | 0.082 | 0.023 | 0.105 |
| con_variables_de_fuga | 20K_fanin200 | logistica | 0.032 | 0.087 | 0.067 | 0.154 |
| con_variables_de_fuga | 20K_fanin200 | red_densa | 0.030 | 0.078 | 0.067 | 0.145 |
| sin_variables_de_fuga | 20K_cycle200 | logistica | 0.135 | 0.306 | 0.023 | 0.329 |
| sin_variables_de_fuga | 20K_cycle200 | red_densa | 0.122 | 0.293 | 0.023 | 0.316 |
| sin_variables_de_fuga | 20K_fanin200 | logistica | 0.136 | 0.274 | 0.067 | 0.341 |
| sin_variables_de_fuga | 20K_fanin200 | red_densa | 0.128 | 0.268 | 0.067 | 0.335 |

## 7. Importancia por permutación (red densa, sin variables de fuga)

| variable | caida_pr_auc | desv |
|---|---|---|
| ciclos_3 | 0.162 | 0.004 |
| ciclos_4 | 0.062 | 0.006 |
| media_envio | 0.061 | 0.009 |
| media_recepcion | 0.053 | 0.008 |
| max_recepcion | 0.043 | 0.001 |
| max_envio | 0.036 | 0.001 |
| intensidad_relativa | 0.032 | 0.005 |
| contrapartes_destino | 0.028 | 0.008 |
| diversidad_origen | 0.027 | 0.003 |
| razon_recibido_enviado | 0.016 | 8.55e-04 |
| ultimo_paso | 0.014 | 0.003 |
| n_envios | 0.014 | 0.003 |
| suma_recepciones | 0.013 | 0.003 |
| dias_activos | 0.012 | 0.005 |
| contrapartes_origen | 0.011 | 0.006 |
