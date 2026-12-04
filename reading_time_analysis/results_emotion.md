# Reply speed by emotion (ChatGPT, English)

n = 144,899 replies, 29,308 conversations; model j-hartmann/emotion-english-distilroberta-base

## % change in reply gap, emotion probability 0 -> 1 and per +0.1 (ref: neutral)

|                                            |     pct |      lo |     hi |     p |   pct_per_0.1 |
|:-------------------------------------------|--------:|--------:|-------:|------:|--------------:|
| ('between (E1)', 'a_anger')                |  24.265 |  14.704 | 34.623 | 0     |         2.196 |
| ('between (E1)', 'a_disgust')              |  27.819 |  18.539 | 37.824 | 0     |         2.485 |
| ('between (E1)', 'a_fear')                 |  20.927 |  13.943 | 28.34  | 0     |         1.918 |
| ('between (E1)', 'a_joy')                  |  -1.996 |  -7.667 |  4.022 | 0.507 |        -0.201 |
| ('between (E1)', 'a_sadness')              |   2.898 |  -4.865 | 11.294 | 0.475 |         0.286 |
| ('between (E1)', 'a_surprise')             |  38.399 |  27.249 | 50.526 | 0     |         3.303 |
| ('between (E1)', 'p_anger')                |  -7.175 | -12.86  | -1.119 | 0.021 |        -0.742 |
| ('between (E1)', 'p_disgust')              |  27.012 |  18.822 | 35.765 | 0     |         2.42  |
| ('between (E1)', 'p_fear')                 | -13.526 | -19.025 | -7.654 | 0     |        -1.443 |
| ('between (E1)', 'p_joy')                  |  20.735 |  12.686 | 29.358 | 0     |         1.902 |
| ('between (E1)', 'p_sadness')              | -16.579 | -22.735 | -9.932 | 0     |        -1.796 |
| ('between (E1)', 'p_surprise')             |   4.296 |  -0.44  |  9.257 | 0.076 |         0.422 |
| ('within-conversation (E2)', 'a_anger')    |  -2.069 |  -6.443 |  2.509 | 0.37  |        -0.209 |
| ('within-conversation (E2)', 'a_disgust')  |   5.367 |  -0.108 | 11.143 | 0.055 |         0.524 |
| ('within-conversation (E2)', 'a_fear')     |   3.312 |  -0.203 |  6.95  | 0.065 |         0.326 |
| ('within-conversation (E2)', 'a_joy')      |  -2.603 |  -7.047 |  2.054 | 0.268 |        -0.263 |
| ('within-conversation (E2)', 'a_sadness')  |  -1.173 |  -6.94  |  4.951 | 0.701 |        -0.118 |
| ('within-conversation (E2)', 'a_surprise') |   5.402 |  -0.187 | 11.304 | 0.058 |         0.527 |
| ('within-conversation (E2)', 'p_anger')    |  -2.235 |  -6.32  |  2.028 | 0.299 |        -0.226 |
| ('within-conversation (E2)', 'p_disgust')  |   0.923 |  -3.54  |  5.594 | 0.69  |         0.092 |
| ('within-conversation (E2)', 'p_fear')     |  -4.891 |  -9.075 | -0.515 | 0.029 |        -0.5   |
| ('within-conversation (E2)', 'p_joy')      |   3.186 |  -1.256 |  7.827 | 0.162 |         0.314 |
| ('within-conversation (E2)', 'p_sadness')  |   5.026 |  -0.191 | 10.515 | 0.059 |         0.492 |
| ('within-conversation (E2)', 'p_surprise') |  -2.924 |  -5.813 |  0.054 | 0.054 |        -0.296 |

R2: E1 0.213, E2 (within) 0.174

## descriptives by dominant emotion of assistant answer

| a_dom    |      n |   share |   median_gap_s |   median_asst_words |   too_fast_long_msgs |
|:---------|-------:|--------:|---------------:|--------------------:|---------------------:|
| neutral  | 118060 |   0.815 |         83.272 |               343   |                0.585 |
| fear     |   7312 |   0.05  |        103.638 |               393   |                0.519 |
| anger    |   5641 |   0.039 |         90.763 |               327   |                0.541 |
| joy      |   5174 |   0.036 |         61.864 |                71   |                0.529 |
| disgust  |   3998 |   0.028 |         92.156 |               333   |                0.501 |
| sadness  |   2436 |   0.017 |         67.189 |               176.5 |                0.487 |
| surprise |   2278 |   0.016 |         73.294 |               146.5 |                0.44  |

## descriptives by dominant emotion of user prompt

| p_dom    |      n |   share |   median_gap_s |   median_asst_words |   too_fast_long_msgs |
|:---------|-------:|--------:|---------------:|--------------------:|---------------------:|
| neutral  | 115155 |   0.795 |         83.542 |               348   |                0.586 |
| surprise |   9690 |   0.067 |         75.012 |               225   |                0.527 |
| anger    |   5188 |   0.036 |         80.97  |               271   |                0.531 |
| disgust  |   4212 |   0.029 |         98.578 |               305.5 |                0.494 |
| joy      |   3833 |   0.026 |         78.573 |               152   |                0.502 |
| fear     |   3802 |   0.026 |        104.416 |               386   |                0.513 |
| sadness  |   3019 |   0.021 |         79.128 |               231   |                0.522 |

## descriptives by dominant emotion of user reply

| r_dom    |      n |   share |   median_gap_s |   median_asst_words |   too_fast_long_msgs |
|:---------|-------:|--------:|---------------:|--------------------:|---------------------:|
| neutral  | 114199 |   0.788 |         83.575 |                 347 |                0.585 |
| surprise |   9721 |   0.067 |         70.733 |                 228 |                0.562 |
| anger    |   5394 |   0.037 |         81.058 |                 259 |                0.521 |
| joy      |   4664 |   0.032 |         76.889 |                 216 |                0.514 |
| disgust  |   4209 |   0.029 |        103.171 |                 300 |                0.479 |
| fear     |   3644 |   0.025 |        115.289 |                 353 |                0.483 |
| sadness  |   3068 |   0.021 |         79.467 |                 230 |                0.536 |

## mirroring: prompt emotion -> reply emotion (row %)

| p_dom    |   anger |   disgust |   fear |   joy |   neutral |   sadness |   surprise |
|:---------|--------:|----------:|-------:|------:|----------:|----------:|-----------:|
| anger    |   0.156 |     0.06  |  0.041 | 0.038 |     0.602 |     0.029 |      0.074 |
| disgust  |   0.08  |     0.14  |  0.034 | 0.031 |     0.629 |     0.022 |      0.063 |
| fear     |   0.049 |     0.036 |  0.115 | 0.035 |     0.662 |     0.035 |      0.067 |
| joy      |   0.039 |     0.022 |  0.025 | 0.154 |     0.634 |     0.034 |      0.091 |
| neutral  |   0.029 |     0.023 |  0.021 | 0.026 |     0.825 |     0.017 |      0.058 |
| sadness  |   0.056 |     0.036 |  0.041 | 0.052 |     0.623 |     0.109 |      0.084 |
| surprise |   0.041 |     0.029 |  0.024 | 0.043 |     0.679 |     0.028 |      0.157 |

## mirroring: answer emotion -> reply emotion (row %)

| a_dom    |   anger |   disgust |   fear |   joy |   neutral |   sadness |   surprise |
|:---------|--------:|----------:|-------:|------:|----------:|----------:|-----------:|
| anger    |   0.118 |     0.064 |  0.037 | 0.033 |     0.651 |     0.027 |      0.07  |
| disgust  |   0.077 |     0.113 |  0.028 | 0.026 |     0.668 |     0.023 |      0.066 |
| fear     |   0.055 |     0.044 |  0.081 | 0.038 |     0.683 |     0.032 |      0.067 |
| joy      |   0.033 |     0.027 |  0.02  | 0.11  |     0.686 |     0.03  |      0.094 |
| neutral  |   0.03  |     0.023 |  0.021 | 0.028 |     0.815 |     0.019 |      0.064 |
| sadness  |   0.071 |     0.045 |  0.035 | 0.041 |     0.644 |     0.073 |      0.09  |
| surprise |   0.051 |     0.038 |  0.036 | 0.06  |     0.643 |     0.029 |      0.143 |

P(reply dominant emotion == prompt dominant emotion) = 0.685; expected by chance = 0.635
