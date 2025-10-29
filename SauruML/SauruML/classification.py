import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import re
import pyphen

# Syllable dictionary for enhanced counting
dic = pyphen.Pyphen(lang='en')

# =====================================================
# STEP 1: LOAD AND PREPARE DATA
# =====================================================

def load_poems(haiku_file, romantic_file):
    """Load poems from text files and create labeled dataset"""
    
    # Load Haiku poems
    with open(haiku_file, 'r', encoding='utf-8') as f:
        haiku_text = f.read()
    
    haiku_poems = []
    for poem in haiku_text.split('\n\n'):
        poem = poem.strip()
        if poem and len(poem.split('\n')) >= 1:
            haiku_poems.append(poem)
    
    # Load Romantic poems
    with open(romantic_file, 'r', encoding='utf-8') as f:
        romantic_text = f.read()
    
    romantic_poems = []
    current_poem = []
    lines = romantic_text.split('\n')
    
    for i, line in enumerate(lines):
        line = line.strip()
        if line:
            current_poem.append(line)
        elif current_poem:
            poem_text = '\n'.join(current_poem)
            if len(poem_text.split()) > 15:
                romantic_poems.append(poem_text)
            current_poem = []
    
    if current_poem:
        poem_text = '\n'.join(current_poem)
        if len(poem_text.split()) > 15:
            romantic_poems.append(poem_text)
    
    # Create DataFrame
    data = []
    for poem in haiku_poems:
        data.append({'text': poem, 'label': 0})  # 0 = Haiku
    for poem in romantic_poems:
        data.append({'text': poem, 'label': 1})  # 1 = Romantic
    
    df = pd.DataFrame(data)
    
    print(f"Loaded {len(haiku_poems)} Haiku poems")
    print(f"Loaded {len(romantic_poems)} Romantic poems")
    print(f"Total dataset size: {len(df)}")
    
    return df

# =====================================================
# STEP 2: ENHANCED FEATURE ENGINEERING
# (Focus on structure, not vocabulary)
# =====================================================

def extract_structural_features(text):
    """Extract vocabulary-independent structural features"""
    
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # Calculate syllables for all words and per line
    syllables_per_line = []
    for line in lines:
        line_syllables = sum([count_syllables(w) for w in line.split()])
        syllables_per_line.append(line_syllables)
    
    features = {
        # CORE DISCRIMINATIVE FEATURES (vocabulary-independent)
        'num_lines': len(lines),
        'num_words': len(words),
        'num_sentences': len(sentences),
        'char_length': len(text),
        
        # Line structure (VERY IMPORTANT for haiku)
        'avg_line_length': np.mean([len(l.split()) for l in lines]) if lines else 0,
        'max_line_length': max([len(l.split()) for l in lines]) if lines else 0,
        'min_line_length': min([len(l.split()) for l in lines]) if lines else 0,
        'line_length_std': np.std([len(l.split()) for l in lines]) if len(lines) > 1 else 0,
        'line_length_range': (max([len(l.split()) for l in lines]) - min([len(l.split()) for l in lines])) if lines else 0,
        
        # Syllable features (CRITICAL for haiku)
        'total_syllables': sum(syllables_per_line),
        'avg_syllables_per_line': np.mean(syllables_per_line) if syllables_per_line else 0,
        'syllable_per_word': sum(syllables_per_line) / len(words) if words else 0,
        'syllable_std': np.std(syllables_per_line) if len(syllables_per_line) > 1 else 0,
        
        # Haiku signature: 5-7-5 pattern
        'matches_575_pattern': check_575_pattern(lines),
        'is_exactly_3_lines': 1 if len(lines) == 3 else 0,
        'syllable_in_575_range': 1 if 15 <= sum(syllables_per_line) <= 19 else 0,
        
        # Word features
        'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
        'max_word_length': max([len(w) for w in words]) if words else 0,
        'unique_word_ratio': len(set([w.lower() for w in words])) / len(words) if words else 0,
        
        # Punctuation (haiku use less)
        'num_commas': text.count(','),
        'num_periods': text.count('.'),
        'num_exclamations': text.count('!'),
        'num_questions': text.count('?'),
        'num_semicolons': text.count(';'),
        'num_colons': text.count(':'),
        'num_dashes': text.count('—') + text.count('–') + text.count('-'),
        'punctuation_per_word': (text.count(',') + text.count('.') + text.count('!') + text.count('?')) / len(words) if words else 0,
        'total_punctuation': sum(1 for c in text if c in ',.!?;:—–-'),
        
        # Case and formatting
        'uppercase_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0,
        'title_case_words': sum(1 for w in words if w.istitle()) / len(words) if words else 0,
        
        # Rhyme patterns (romantic poems rhyme more)
        'rhyme_score': detect_rhyme_pattern(lines),
        'repetition_score': calculate_repetition(words),
        
        # Ratio features (VERY discriminative)
        'words_per_line': len(words) / len(lines) if lines else 0,
        'chars_per_word': len(text.replace(' ', '').replace('\n', '')) / len(words) if words else 0,
        'lines_per_sentence': len(lines) / len(sentences) if sentences else 0,
        'words_per_sentence': len(words) / len(sentences) if sentences else 0,
        
        # Brevity score (haiku are brief)
        'brevity_score': 1 / (len(words) + 1),  # Inverse of word count
        'conciseness': len(set([w.lower() for w in words])) / (len(words) + 1) if words else 0,

        # Per-line syllable counts (important)
        'syllables_line_1': syllables_per_line[0] if len(syllables_per_line) > 0 else 0,
        'syllables_line_2': syllables_per_line[1] if len(syllables_per_line) > 1 else 0,
        'syllables_line_3': syllables_per_line[2] if len(syllables_per_line) > 2 else 0,
    }
    
    return features


def count_syllables(word):
    """Syllable counter using pyphen hyphenation"""
    word = word.lower().strip(".,!?;:'\"()[]{}—–-")
    if not word:
        return 0
    
    hyphenated = dic.inserted(word)
    syllables = hyphenated.count('-') + 1
    return max(1, syllables)


def check_575_pattern(lines):
    """Check for 5-7-5 syllable pattern with tolerance"""
    if len(lines) != 3:
        return 0
    
    syllables = [sum([count_syllables(w) for w in line.split()]) for line in lines]
    
    # Strict check
    if syllables == [5, 7, 5]:
        return 1.0
    
    # Relaxed check (±1 syllable tolerance)
    if (4 <= syllables[0] <= 6 and 
        6 <= syllables[1] <= 8 and 
        4 <= syllables[2] <= 6):
        return 0.7
    
    return 0


def detect_rhyme_pattern(lines):
    """Enhanced rhyme detection"""
    if len(lines) < 2:
        return 0
    
    last_words = []
    for line in lines:
        words = line.split()
        if words:
            word = words[-1].lower().strip('.,!?;:"\'-')
            if len(word) > 2:
                last_words.append(word)
    
    if len(last_words) < 2:
        return 0
    
    rhyme_count = 0
    for i in range(len(last_words) - 1):
        for j in range(i + 1, min(i + 3, len(last_words))):  # Check nearby lines
            if len(last_words[i]) >= 3 and len(last_words[j]) >= 3:
                # Strong rhyme (last 3 chars match)
                if last_words[i][-3:] == last_words[j][-3:]:
                    rhyme_count += 1.0
                # Weak rhyme (last 2 chars match)
                elif last_words[i][-2:] == last_words[j][-2:]:
                    rhyme_count += 0.5
    
    return min(rhyme_count / len(lines), 1.0)


def calculate_repetition(words):
    """Calculate word repetition score"""
    if len(words) < 2:
        return 0
    
    word_counts = {}
    for word in words:
        word = word.lower().strip('.,!?;:"\'-')
        if len(word) > 2:
            word_counts[word] = word_counts.get(word, 0) + 1
    
    if not word_counts:
        return 0
    
    repeated = sum(count - 1 for count in word_counts.values() if count > 1)
    return repeated / len(words)


def create_feature_matrix(df, tfidf=None, fit_tfidf=True):
    """Create feature matrix prioritizing structural features"""
    
    # Extract structural features
    print("Extracting structural features...")
    structural_features = df['text'].apply(extract_structural_features)
    structural_df = pd.DataFrame(structural_features.tolist())
    
    # TF-IDF features (minimal, for support only)
    print("Extracting TF-IDF features...")
    if fit_tfidf:
        tfidf = TfidfVectorizer(
            max_features=30,  # Very limited
            stop_words='english',
            ngram_range=(1, 1),
            min_df=3,
            max_df=0.6,
            sublinear_tf=True
        )
        tfidf_matrix = tfidf.fit_transform(df['text'])
    else:
        tfidf_matrix = tfidf.transform(df['text'])
    
    tfidf_df = pd.DataFrame(
        tfidf_matrix.toarray(), 
        columns=[f'tfidf_{i}' for i in range(tfidf_matrix.shape[1])]
    )
    
    # Combine features (structural first - most important)
    features = pd.concat([structural_df, tfidf_df], axis=1)
    
    print(f"Structural features: {structural_df.shape[1]}")
    print(f"TF-IDF features: {tfidf_df.shape[1]}")
    print(f"Total features: {features.shape[1]}")
    
    return features, tfidf, structural_df.columns.tolist()


# =====================================================
# STEP 3: PROPER TRAIN-TEST SPLIT (NO LEAKAGE!)
# =====================================================

def train_random_forest(X_train, y_train):
    """Train Random Forest with proper configuration"""
    
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf


# =====================================================
# STEP 4: EVALUATION
# =====================================================

def evaluate_model(model, X_test, y_test, feature_names):
    """Comprehensive model evaluation"""
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n{'='*60}")
    print(f"MODEL EVALUATION")
    print(f"{'='*60}")
    print(f"Accuracy: {accuracy:.4f}")
    
    print(f"\n{classification_report(y_test, y_pred, target_names=['Haiku', 'Romantic'])}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Haiku', 'Romantic'],
                yticklabels=['Haiku', 'Romantic'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("Confusion matrix saved as 'confusion_matrix.png'")
    
    # Feature Importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nTop 20 Most Important Features:")
    print(feature_importance.head(20).to_string(index=False))
    
    # Plot
    plt.figure(figsize=(10, 10))
    top_features = feature_importance.head(25)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title('Top 25 Feature Importances')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("Feature importance plot saved as 'feature_importance.png'")
    
    return accuracy, feature_importance


def predict_new_poem(model, tfidf, poem_text, structural_features_list, scaler):
    """Predict new poem classification"""
    
    structural = pd.DataFrame([extract_structural_features(poem_text)])
    tfidf_features = tfidf.transform([poem_text])
    tfidf_df = pd.DataFrame(
        tfidf_features.toarray(),
        columns=[f'tfidf_{i}' for i in range(tfidf_features.shape[1])]
    )
    features = pd.concat([structural, tfidf_df], axis=1)
    features_scaled = scaler.transform(features)
    
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    label = 'haiku' if prediction == 0 else 'romantic'
    
    print(f"  [DEBUG] Lines: {structural['num_lines'].values[0]}, Words: {structural['num_words'].values[0]}, Syllables: {structural['total_syllables'].values[0]}")
    print(f"  [DEBUG] 5-7-5 score: {structural['matches_575_pattern'].values[0]:.2f}, 3 lines: {structural['is_exactly_3_lines'].values[0]}")

    return label, probabilities


# =====================================================
# MAIN EXECUTION
# =====================================================

def main():
    print("="*60)
    print("ROMANTIC vs HAIKU POETRY CLASSIFICATION")
    print("Enhanced Syllable Counting & Features")
    print("="*60)
    
    df = load_poems('Haiku.txt', 'Romantic.txt')
    
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['label']
    )
    
    print(f"Training set: {len(train_df)} samples")
    print(f"  - Haiku: {sum(train_df['label'] == 0)}")
    print(f"  - Romantic: {sum(train_df['label'] == 1)}")
    print(f"Test set: {len(test_df)} samples")
    print(f"  - Haiku: {sum(test_df['label'] == 0)}")
    print(f"  - Romantic: {sum(test_df['label'] == 1)}")
    
    X_train, tfidf, structural_cols = create_feature_matrix(train_df, fit_tfidf=True)
    y_train = train_df['label'].values
    
    X_test, _, _ = create_feature_matrix(test_df, tfidf=tfidf, fit_tfidf=False)
    y_test = test_df['label'].values
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = train_random_forest(X_train_scaled, y_train)
    
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    print(f"Cross-validation scores: {[f'{s:.3f}' for s in cv_scores]}")
    print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    accuracy, feature_importance = evaluate_model(
        model, X_test_scaled, y_test, X_train.columns
    )
    
    print("\n" + "="*60)
    print("TESTING ON NEW POEMS (Not in training data)")
    print("="*60)
    
    test_poems = [
        ("Ancient pond —\nA frog jumps in,\nWater's sound.", "Haiku"),
        ("Shall I compare thee to a summer's day?\nThou art more lovely and more temperate.\nRough winds do shake the darling buds of May,\nAnd summer's lease hath all too short a date.", "Romantic"),
        ("Falling autumn leaves\nRed and gold drift to the ground\nWinter approaches", "Haiku"),
        ("Green and silent night\nStars whisper ancient secrets\nMoon smiles down on earth", "Haiku"),
        ("O my Love is like a red, red rose\nThat's newly sprung in June;\nO my Love is like the melody\nThat's sweetly played in tune.", "Romantic"),
        ("Winter morning frost\nIce crystals on the window\nSilent beauty waits", "Haiku")
    ]
    
    correct = 0
    for poem, true_label in test_poems:
        pred, probs = predict_new_poem(model, tfidf, poem, structural_cols, scaler)
        is_correct = pred.lower() == true_label.lower()
        if is_correct:
            correct += 1
        
        print(f"\nPoem: {poem[:60]}...")
        print(f"True: {true_label} | Predicted: {pred} | Haiku={probs[0]:.3f}, Romantic={probs[1]:.3f}")
        print(f"{'✓ CORRECT' if is_correct else '✗ WRONG'}")
    
    print(f"\n{'='*60}")
    print(f"New Poems Accuracy: {correct}/{len(test_poems)} = {correct/len(test_poems):.1%}")
    print(f"Test Set Accuracy: {accuracy:.1%}")
    print("="*60)
    
    return model, tfidf, scaler, structural_cols, accuracy


if __name__ == "__main__":
    model, tfidf, scaler, structural_cols, accuracy = main()
    
    import pickle
    with open('poetry_classifier.pkl', 'wb') as f:
        pickle.dump({
            'model': model, 
            'tfidf': tfidf, 
            'scaler': scaler,
            'structural_cols': structural_cols
        }, f)
    print("\nModel saved as 'poetry_classifier.pkl'")
