def calculate_risk(text, sentiment_pred, topic_pred):
    """
    Определяет уровень риска на основе текста, тональности и темы.
    """
    text = text.lower()
    
    # Критические триггеры
    # стемминг, чтобы поймать "мошенники", "мошенников", "мошенничество".
    critical_keywords = [
        # Криминал и Безопасность
        "украли", "мошенник", "вор", "краж", "аферист", "взлом", 
        
        # Юридические угрозы и Регуляторы
        "прокуратур", "суд", "полици", "цб", "центробанк", 
        "роспотребнадзор", "претензи", "омбудсмен", "незаконн", "стать", 
        
        # Конфликты и Угрозы
        "коллектор", "угрож", "вымогал", "шантаж",
        
        # Обвинения банка
        "обман", "лохотрон", "развод", "списали", "верните", 
        "некомпетент", "халатн"
    ]
    
    found_keywords = [w for w in critical_keywords if w in text]
    
    if found_keywords:
        return {
            "level": "CRITICAL",
            "color": "red",
            "description": f"🚨 Триггеры опасности: {', '.join(found_keywords)}"
        }

    # Матрица рисков
    if sentiment_pred == 1:
        return {
            "level": "LOW",
            "color": "green",
            "description": "✅ Клиент лоялен"
        }
    
    else:
        high_risk_topics = ["security", "credits", "cards_daily"]
        
        medium_risk_topics = ["remote_services", "service"]
        
        if topic_pred in high_risk_topics:
            return {
                "level": "HIGH",
                "color": "orange",
                "description": f"🔥 Негатив в чувствительной теме ({topic_pred})"
            }
        else:
            return {
                "level": "MEDIUM",
                "color": "yellow",
                "description": f"⚠️ Жалоба на сервис ({topic_pred})"
            }