# Resultados de esta ejecución (backend: numpy, 10 semillas)

Entrenamiento: `20K_fanin200cycle200`. Prueba: los demás escenarios.

## 1. Variables más discriminantes (Cliff's delta, escenario de entrenamiento)

| variable | mediana_fraude | mediana_no_fraude | cliffs_delta | magnitud | p_ajustado_BH | es_variable_de_fuga |
|---|---|---|---|---|---|---|
| n_montos_pequenos | 1.000 | 0.000 | 0.681 | grande | 0.000 | True |
| prop_montos_pequenos | 0.074 | 0.000 | 0.681 | grande | 0.000 | True |
| n_tx | 15.000 | 9.000 | 0.556 | grande | 0.000 | False |
| intensidad_relativa | 0.019 | 0.011 | 0.516 | grande | 3.41e-286 | False |
| dias_activos | 14.000 | 9.000 | 0.501 | grande | 1.63e-271 | False |
| n_recepciones | 7.000 | 4.000 | 0.479 | grande | 1.36e-250 | False |
| min_envio | 100.975 | 248.400 | -0.478 | grande | 1.19e-246 | True |
| min_recepcion | 106.510 | 138.300 | -0.458 | mediana | 1.18e-226 | True |
| contrapartes_origen | 7.000 | 4.000 | 0.451 | mediana | 1.16e-222 | False |
| max_tx_en_un_dia | 2.000 | 1.000 | 0.439 | mediana | 5.65e-302 | False |
| n_duplicados_colapsados | 0.000 | 0.000 | 0.412 | mediana | 0.000 | True |
| suma_recepciones | 1907.580 | 1202.890 | 0.408 | mediana | 2.95e-180 | False |
| ciclos_4 | 1.000 | 0.000 | 0.395 | mediana | 0.000 | False |
| n_envios | 7.000 | 5.000 | 0.375 | mediana | 1.59e-154 | False |
| pico_relativo_dia | 0.004 | 0.002 | 0.366 | mediana | 6.93e-145 | False |

## 2. Red densa vs. regresión logística (media de las semillas)

| experimento | conjunto | red_media | red_sd | log_media | log_sd | dif_media_red_menos_log | dif_IC95_inf | dif_IC95_sup | p_wilcoxon | semillas_donde_red_gana |
|---|---|---|---|---|---|---|---|---|---|---|
| con_variables_de_fuga | 20K_cycle200 | 0.789 | 0.005 | 0.786 | 0.001 | 0.003 | -2.08e-04 | 0.007 | 0.084 | 9 |
| con_variables_de_fuga | 20K_fanin200 | 0.782 | 0.004 | 0.783 | 5.10e-04 | -4.22e-04 | -0.004 | 0.003 | 0.557 | 6 |
| sin_variables_de_fuga | 20K_cycle200 | 0.716 | 0.010 | 0.704 | 0.003 | 0.011 | 0.003 | 0.019 | 0.020 | 9 |
| sin_variables_de_fuga | 20K_fanin200 | 0.773 | 0.004 | 0.763 | 0.001 | 0.010 | 0.007 | 0.013 | 0.002 | 10 |

## 3. Caída de PR-AUC al quitar las variables de fuga

| modelo | conjunto | pr_auc_con_fuga | pr_auc_sin_fuga | caida | p_wilcoxon |
|---|---|---|---|---|---|
| logistica | 20K_cycle200 | 0.786 | 0.704 | 0.082 | 0.002 |
| logistica | 20K_fanin200 | 0.783 | 0.763 | 0.020 | 0.002 |
| red_densa | 20K_cycle200 | 0.789 | 0.716 | 0.073 | 0.002 |
| red_densa | 20K_fanin200 | 0.782 | 0.773 | 0.010 | 0.004 |

## 4. Intervalos bootstrap (95 %)

| experimento | conjunto | cantidad | estimado | IC95_inf | IC95_sup | IC_excluye_cero |
|---|---|---|---|---|---|---|
| con_variables_de_fuga | 20K_cycle200 | PR-AUC red | 0.792 | 0.769 | 0.817 | False |
| con_variables_de_fuga | 20K_cycle200 | PR-AUC logística | 0.787 | 0.762 | 0.812 | False |
| con_variables_de_fuga | 20K_cycle200 | PR-AUC diferencia (red - log) | 0.006 | -6.89e-05 | 0.011 | False |
| con_variables_de_fuga | 20K_cycle200 | Recall@top5% red | 0.733 | 0.706 | 0.760 | False |
| con_variables_de_fuga | 20K_cycle200 | Recall@top5% logística | 0.730 | 0.702 | 0.757 | False |
| con_variables_de_fuga | 20K_cycle200 | Recall@top5% diferencia (red - log) | 0.003 | -0.007 | 0.015 | False |
| con_variables_de_fuga | 20K_fanin200 | PR-AUC red | 0.783 | 0.758 | 0.808 | False |
| con_variables_de_fuga | 20K_fanin200 | PR-AUC logística | 0.782 | 0.757 | 0.807 | False |
| con_variables_de_fuga | 20K_fanin200 | PR-AUC diferencia (red - log) | 7.91e-04 | -0.003 | 0.005 | False |
| con_variables_de_fuga | 20K_fanin200 | Recall@top5% red | 0.733 | 0.705 | 0.762 | False |
| con_variables_de_fuga | 20K_fanin200 | Recall@top5% logística | 0.735 | 0.707 | 0.762 | False |
| con_variables_de_fuga | 20K_fanin200 | Recall@top5% diferencia (red - log) | -0.002 | -0.009 | 0.005 | False |
| sin_variables_de_fuga | 20K_cycle200 | PR-AUC red | 0.725 | 0.700 | 0.752 | False |
| sin_variables_de_fuga | 20K_cycle200 | PR-AUC logística | 0.704 | 0.676 | 0.731 | False |
| sin_variables_de_fuga | 20K_cycle200 | PR-AUC diferencia (red - log) | 0.021 | 0.010 | 0.033 | True |
| sin_variables_de_fuga | 20K_cycle200 | Recall@top5% red | 0.676 | 0.648 | 0.702 | False |
| sin_variables_de_fuga | 20K_cycle200 | Recall@top5% logística | 0.670 | 0.644 | 0.696 | False |
| sin_variables_de_fuga | 20K_cycle200 | Recall@top5% diferencia (red - log) | 0.006 | -0.010 | 0.022 | False |
| sin_variables_de_fuga | 20K_fanin200 | PR-AUC red | 0.772 | 0.746 | 0.797 | False |
| sin_variables_de_fuga | 20K_fanin200 | PR-AUC logística | 0.762 | 0.734 | 0.787 | False |
| sin_variables_de_fuga | 20K_fanin200 | PR-AUC diferencia (red - log) | 0.010 | 0.004 | 0.017 | True |
| sin_variables_de_fuga | 20K_fanin200 | Recall@top5% red | 0.728 | 0.701 | 0.756 | False |
| sin_variables_de_fuga | 20K_fanin200 | Recall@top5% logística | 0.725 | 0.697 | 0.753 | False |
| sin_variables_de_fuga | 20K_fanin200 | Recall@top5% diferencia (red - log) | 0.003 | -0.007 | 0.012 | False |

## 5. McNemar

| experimento | conjunto | red_acierta_log_falla | log_acierta_red_falla | p_mcnemar_exacto |
|---|---|---|---|---|
| con_variables_de_fuga | 20K_cycle200 | 34 | 11 | 8.24e-04 |
| con_variables_de_fuga | 20K_fanin200 | 45 | 9 | 7.29e-07 |
| sin_variables_de_fuga | 20K_cycle200 | 195 | 102 | 7.40e-08 |
| sin_variables_de_fuga | 20K_fanin200 | 165 | 80 | 5.97e-08 |

## 6. Calibración

| experimento | conjunto | modelo | brier | ECE | prevalencia | prob_media_predicha |
|---|---|---|---|---|---|---|
| con_variables_de_fuga | 20K_cycle200 | logistica | 0.062 | 0.191 | 0.047 | 0.238 |
| con_variables_de_fuga | 20K_cycle200 | red_densa | 0.061 | 0.191 | 0.047 | 0.239 |
| con_variables_de_fuga | 20K_fanin200 | logistica | 0.063 | 0.191 | 0.048 | 0.239 |
| con_variables_de_fuga | 20K_fanin200 | red_densa | 0.062 | 0.191 | 0.048 | 0.239 |
| sin_variables_de_fuga | 20K_cycle200 | logistica | 0.079 | 0.211 | 0.047 | 0.258 |
| sin_variables_de_fuga | 20K_cycle200 | red_densa | 0.088 | 0.213 | 0.047 | 0.260 |
| sin_variables_de_fuga | 20K_fanin200 | logistica | 0.080 | 0.214 | 0.048 | 0.262 |
| sin_variables_de_fuga | 20K_fanin200 | red_densa | 0.089 | 0.215 | 0.048 | 0.262 |

## 7. Importancia por permutación (red densa, sin variables de fuga)

| variable | caida_pr_auc | desv |
|---|---|---|
| media_envio | 0.611 | 0.002 |
| max_envio | 0.518 | 0.006 |
| diversidad_origen | 0.318 | 0.003 |
| saldo_inicial | 0.308 | 0.006 |
| suma_envios | 0.268 | 0.004 |
| media_recepcion | 0.216 | 0.004 |
| razon_fan_in_out | 0.182 | 0.003 |
| max_recepcion | 0.166 | 0.005 |
| diversidad_destino | 0.152 | 0.003 |
| ciclos_2 | 0.123 | 0.002 |
| n_tx | 0.110 | 0.004 |
| tiene_transacciones | 0.073 | 6.87e-04 |
| ciclos_3 | 0.068 | 0.003 |
| contrapartes_origen | 0.055 | 0.001 |
| n_envios | 0.041 | 0.004 |
