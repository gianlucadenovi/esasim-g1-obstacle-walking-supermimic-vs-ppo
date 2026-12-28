# Log of plan 3

26 December 2026, 3:40 AM Eastern, before any C-SuperMimic training of seeds 6 to 11.

- Run 2104: stopped by a programming error after the first training; nothing kept.
- Run 2105: void. The price was zero inside the recorded GPU step, so the three trainings were ordinary SuperMimic, seed 1, repeated. They show the spread between repeats: total energy 816 to 893 J/m, J50 51.7 to 54.1 N s.
- Run 2119: the pilot, with the price working. Seed 1, total energy at kappa = 1 and J50: SuperMimic 815 J/m, 52.4 N s; price 10 %: 560, 53.6; 20 %: 461, 56.9; 40 %: 389, 53.7. All finish at least 99 % of calm walks.
- Chosen by the rule of plan3.md: 40 %.
- Seen in the pilot, and to be looked at in the six seeds without a claim: with 8 kg on the torso the policy walked 13 % of the course at the 40 % price against 92 % without a price; with commands 40 ms late 34 % against 9 %; it walks at 0.54 instead of 0.59 m/s.
- PPO seeds 7 and 8 from scratch (run 2107): 310 million steps each, both finish 100 %.
