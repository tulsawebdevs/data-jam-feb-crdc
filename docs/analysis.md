# CRDC Deep Analysis Report (2021-22)

## Executive Summary

This report synthesizes school- and LEA-level metrics on opportunity, discipline, digital access, supports, and representation using curated `analysis.*` tables derived from seeded CRDC raw data.

## Headline Findings

1. 53.88% of schools report offering AP coursework.
2. 55.80% of schools report gifted/talented programs.
3. 92.94% of schools report fiber internet; 95.64% report schoolwide Wi-Fi.
4. High-support schools differ from low-support schools by 0.45 discipline events per 100 students (FDR q=0.0000).
5. Support-tier gradient: high-support schools are -0.05 SD higher on STEM access index (FDR q=0.0000).
6. Digital-tier gradient: high-digital schools are 0.32 SD higher on STEM access index (FDR q=0.0000).
7. Strongest pairwise association observed: gifted_enrollment_rate vs opportunity_index (r=0.773, q=0.0000).
8. State spread in opportunity index: top=NV (0.53) vs bottom=FL (-0.49).
9. Discipline burden varies substantially: highest state-level average=SC (19.86) vs lowest=PR (0.04).
10. Median gifted representation gap: IDEA=-10.89 percentage points, ELL=-4.52 percentage points.
11. Best discipline-risk classifier: random_forest_classifier with ROC AUC=0.769.
12. Best opportunity-index regressor: random_forest_regressor with R²=0.249.
13. State readiness spread: NY leads (score=0.892; Opportunity Leading) while LA trails (score=0.200; Needs Targeted Support).
14. Most common school archetype: Digital-Forward / Support Constraints (70,638 schools), with avg opportunity index -0.90 and discipline rate 6.95.

## Method Overview

- **Data source**: CRDC 2021-22 tables loaded in `raw.*` and transformed to typed `analysis.*` facts/dimensions.
- **Metric framework**: domain-specific rates and indexes (support, digital access, STEM access, representation gap).
- **Inferential stats**: Welch t-tests, Mann-Whitney U tests, Pearson correlations, FDR correction.
- **Predictive layer**: interpretable baseline models (logistic/elastic net) with tree model benchmarks.
- **Interpretation guardrail**: findings are associative/predictive, not causal.

## Top LEA Opportunity Profiles

| lea_state | lea_name | schools | opportunity_index | discipline_event_rate | ap_enrollment_rate | digital_access_index |
| --- | --- | --- | --- | --- | --- | --- |
| IL | Il Mathematics & Science Academy | 1 | 14.475681352045294 | 3.9877300613496933 | 0.0 | 1.0 |
| IN | Indiana Academy for Sci Math Hmn | 1 | 14.399301001557914 | 1.4563106796116505 | 56.79611650485437 | 1.0 |
| VA | MAGGIE L. WALKER GOV SCH | 1 | 11.989891520831316 | 0.0 | 48.54881266490765 | 1.0 |
| IN | Signature School Inc | 1 | 11.96498338347433 | 0.7751937984496123 | 91.7312661498708 | 1.0 |
| NJ | Monmouth County Vocational School District | 6 | 11.078996412303372 | 1.497672774402097 | 31.77557560881173 | 1.0 |
| NV | DAVIDSON ACADEMY SCHOOL DISTRICT | 1 | 11.034550530185607 | 0.0 | 0.0 | 1.0 |
| VA | APPOMATTOX REGIONAL GOV SCH | 1 | 9.570297348599933 | 0.0 | 14.619883040935672 | 1.0 |
| UT | Vanguard Academy | 1 | 8.709635599605653 | 2.9585798816568047 | 0.0 | 0.75 |
| NJ | Bergen County Vocational Technical School District | 6 | 7.456722610219313 | 0.03721606332860471 | 38.22898733253877 | 1.0 |
| LA | Benjamin Franklin High School | 1 | 6.764707178091967 | 0.992063492063492 | 79.76190476190477 | 1.0 |
| IL | Township HSD 214 | 10 | 6.46690561045689 | 4.45940176585922 | 40.958600183873884 | 1.0 |
| WA | Summit Public School: Olympus | 1 | 6.063018891885871 | 0.0 | 77.63975155279503 | 0.75 |
| NJ | Ramapo Indian Hills Regional High School District | 2 | 5.845815802717783 | 2.8418395791482096 | 32.56225989466821 | 0.75 |
| TX | FORT WORTH ACADEMY OF FINE ARTS | 2 | 5.724667798619275 | 3.214142225793491 | 5.969121276473627 | 1.0 |
| NJ | Freehold Regional High School District | 6 | 5.672374803793097 | 3.6990949374889284 | 30.08263272311925 | 0.75 |

## Additional Exploration Lenses

### State Readiness Profiles

| lea_state | policy_readiness_score | state_profile | opportunity_index | discipline_event_rate | digital_access_index | support_index |
| --- | --- | --- | --- | --- | --- | --- |
| NY | 0.8922322775263952 | Opportunity Leading | 2.4024476642429935 | 4.84808201574771 | 0.8498778478712012 | -0.0074106376370606086 |
| MD | 0.8615384615384617 | Opportunity Leading | 3.400484746300348 | 3.988567534197715 | 0.8954191831127768 | -0.06246898408712662 |
| NJ | 0.7689291101055806 | Strong Momentum | 1.9228702682314702 | 4.9236546401766335 | 0.7940368730737183 | -0.010595125743865348 |
| CT | 0.740422322775264 | Strong Momentum | -0.08358794717205692 | 6.055935845717993 | 0.8559165404603121 | -0.01148531758954087 |
| DC | 0.7266968325791855 | Strong Momentum | 2.1043395021072353 | 5.338484592967153 | 0.7582171185130909 | 0.0104331845248544 |
| MN | 0.7036953242835595 | Strong Momentum | 2.105772816994794 | 4.144770585555695 | 0.8232461085353366 | -0.06244438179082182 |
| IL | 0.6996229260935143 | Strong Momentum | 1.7574801454441438 | 6.515829221447805 | 0.7900007837609154 | -0.0471918639730935 |
| MA | 0.682579185520362 | Strong Momentum | -0.14854599444949326 | 3.1578763354335386 | 0.7952694365767995 | -0.016331274920345588 |
| VA | 0.6795625942684766 | Strong Momentum | 0.28123751997073476 | 8.771817851338485 | 0.8671191092032796 | -0.04679642703007284 |
| CA | 0.6723227752639518 | Strong Momentum | 0.7585850260885149 | 2.970498910528411 | 0.8357435665610092 | -0.12272930311760387 |
| WA | 0.6564102564102565 | Strong Momentum | 0.28102796627434246 | 3.8487312003147505 | 0.8489965508184805 | -0.09372881258275365 |
| PR | 0.6509803921568628 | Strong Momentum | -0.571607260273324 | 0.03735937321150548 | 0.9253332283694371 | -0.00957734952796526 |

### School Archetypes (Clustered Profiles)

| archetype_id | archetype_label | schools | opportunity_index | discipline_event_rate | support_index | digital_access_index |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | Digital-Forward / Support Constraints | 70638 | -0.9036489915236878 | 6.949056925559436 | -0.02009007796460548 | 0.856030328798186 |
| 0 | Support-Forward / Digital Constraints | 17962 | -1.0090038716772256 | 5.30504220130784 | 0.0436101392949929 | 0.41833685929554987 |
| 2 | Digital-Forward / Support Constraints | 6853 | 1.0212318560658125 | 8.56871292420357 | -0.05159240402465702 | 0.8494160583941606 |
| 3 | Opportunity-Rich / Lower Discipline | 1743 | 3.7539760883689355 | 6.346479212474653 | 0.015672984721930804 | 0.8545254496747033 |
| 5 | Opportunity-Constrained / Higher Discipline | 797 | -1.290064820913522 | 7.950256928960253 | -0.03955843681693603 | 0.7457130907570055 |
| 1 | Support-Forward / Digital Constraints | 17 |  | 0.0 | 60.590515787032764 | 0.75 |

## Figure Inventory (Static)



## Figure Inventory (Interactive)



## Caveats

1. Source tables encode substantial missingness and sentinel values; these were normalized but still constrain certainty.
2. School-level counts and events are cross-sectional and should not be treated as longitudinal trajectories.
3. Domain aggregates involve denominator choices that can affect ranking sensitivity.
4. Predictive models are diagnostic aids, not decision systems.

## Next Steps

1. Expand subgroup equity analysis with robust uncertainty decomposition.
2. Add state-specific methodological appendices.
3. Introduce longitudinal components if additional years become available.
