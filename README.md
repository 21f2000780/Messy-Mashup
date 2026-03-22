# DL-21f2000780-t12026
Dl genai project 
Roll No -  21f2000780


Problem Statement:

Classify audio mashups into one of **10 music genres**: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock.


**The challenge:** Training data is clean isolated instrument stems. Test data is noisy mashups constructed by:
- Mixing stems from **different songs** of the same genre
- Applying **tempo adjustments** for synchronisation
- Adding **ESC-50 environmental noise** at random intensities


This train-test distribution mismatch is the core difficulty — models that score 0.70 on validation can score 0.10 on Kaggle.

Best Result achieved by


AST Fine-tuned model - val f1 was around 0.82+ and kaggle f1 score  0.938
