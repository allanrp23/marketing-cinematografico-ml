import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = Flask(__name__)

# --- PARTE DE MACHINE LEARNING: ALGORITMO DE PREDICCIÓN ---

# Definición de las preguntas y las respuestas con su puntuación
# La clave 'valor' es el superhéroe que recibe el punto por esa respuesta
quiz_data = {
    "Vengadores": [
        {
            "pregunta": "¿Qué valor te define mejor?",
            "opciones": [
                {"texto": "La ambición y la inteligencia", "valor": "Iron Man"},
                {"texto": "La justicia y el deber", "valor": "Captain America"},
                {"texto": "La valentía y el honor", "valor": "Thor"},
                {"texto": "La calma y la protección", "valor": "Hulk"},
                {"texto": "La lealtad y el sacrificio", "valor": "Black Widow"}
            ]
        },
        {
            "pregunta": "¿Qué tipo de desafío te atrae más?",
            "opciones": [
                {"texto": "Resolver un problema tecnológico complejo", "valor": "Iron Man"},
                {"texto": "Liderar a un equipo en una batalla", "valor": "Captain America"},
                {"texto": "Enfrentarte a un enemigo formidable en combate", "valor": "Thor"},
                {"texto": "Trabajar solo en un experimento científico", "valor": "Hulk"},
                {"texto": "Infiltrarte en un lugar secreto", "valor": "Black Widow"}
            ]
        },
        {
            "pregunta": "En un equipo, ¿cuál es tu rol ideal?",
            "opciones": [
                {"texto": "El genio que diseña las estrategias", "valor": "Iron Man"},
                {"texto": "El líder que inspira a los demás", "valor": "Captain America"},
                {"texto": "El guerrero más poderoso del grupo", "valor": "Thor"},
                {"texto": "El apoyo silencioso pero fundamental", "valor": "Hulk"},
                {"texto": "El experto en sigilo y combate", "valor": "Black Widow"}
            ]
        }
    ],
    "Guardianes de la Galaxia": [
        {
            "pregunta": "¿Cuál es tu forma de ser?",
            "opciones": [
                {"texto": "Bromista e impulsivo", "valor": "Star-Lord"},
                {"texto": "Seria y determinada", "valor": "Gamora"},
                {"texto": "Literal y protector", "valor": "Drax"},
                {"texto": "Ingenioso y sarcástico", "valor": "Rocket Raccoon"},
                {"texto": "Noble e inocente", "valor": "Groot"}
            ]
        },
        {
            "pregunta": "En una situación de conflicto, ¿qué harías?",
            "opciones": [
                {"texto": "Haría un plan audaz y arriesgado", "valor": "Star-Lord"},
                {"texto": "Me lanzaría directamente al combate", "valor": "Gamora"},
                {"texto": "Buscaría venganza por los míos", "valor": "Drax"},
                {"texto": "Crearía una trampa con mi ingenio", "valor": "Rocket Raccoon"},
                {"texto": "Me sacrificaría para proteger a mis amigos", "valor": "Groot"}
            ]
        },
        {
            "pregunta": "¿Qué tipo de relación valoras más?",
            "opciones": [
                {"texto": "El romance y la aventura", "valor": "Star-Lord"},
                {"texto": "La lealtad incondicional", "valor": "Gamora"},
                {"texto": "El honor y la amistad", "valor": "Drax"},
                {"texto": "La camaradería de un equipo", "valor": "Rocket Raccoon"},
                {"texto": "La familia que elijo", "valor": "Groot"}
            ]
        }
    ],
    "Mutantes": [
        {
            "pregunta": "¿Cuál de estas debilidades te representa?",
            "opciones": [
                {"texto": "Un pasado traumático", "valor": "Wolverine"},
                {"texto": "Las limitaciones físicas", "valor": "Professor X"},
                {"texto": "El extremismo en mis ideas", "valor": "Magneto"},
                {"texto": "La pérdida de control sobre mis emociones", "valor": "Jean Grey"},
                {"texto": "Las dudas internas", "valor": "Storm"}
            ]
        },
        {
            "pregunta": "Tu motivación principal en la vida es...",
            "opciones": [
                {"texto": "Proteger a los débiles", "valor": "Wolverine"},
                {"texto": "La convivencia pacífica entre todos", "valor": "Professor X"},
                {"texto": "Proteger a los míos a toda costa", "valor": "Magneto"},
                {"texto": "Lograr el control sobre mi potencial", "valor": "Jean Grey"},
                {"texto": "Proteger a los míos y traer equilibrio", "valor": "Storm"}
            ]
        },
        {
            "pregunta": "Si tuvieras un poder, ¿cuál elegirías?",
            "opciones": [
                {"texto": "La fuerza de la regeneración", "valor": "Wolverine"},
                {"texto": "Leer y controlar mentes", "valor": "Professor X"},
                {"texto": "Controlar el metal", "valor": "Magneto"},
                {"texto": "Telequinesis o poderes psíquicos", "valor": "Jean Grey"},
                {"texto": "Manipular el clima", "valor": "Storm"}
            ]
        }
    ],
    "Cuatro Fantásticos": [
        {
            "pregunta": "¿Cuál es tu rasgo de personalidad más fuerte?",
            "opciones": [
                {"texto": "Ser lógico y científico", "valor": "Mr. Fantastic"},
                {"texto": "Empático y protector", "valor": "Invisible Woman"},
                {"texto": "Divertido y aventurero", "valor": "Human Torch"},
                {"texto": "Rudo y leal", "valor": "The Thing"},
            ]
        },
        {
            "pregunta": "Tu mayor motivación es...",
            "opciones": [
                {"texto": "Resolver los misterios del universo", "valor": "Mr. Fantastic"},
                {"texto": "Proteger a mi familia y amigos", "valor": "Invisible Woman"},
                {"texto": "Demostrar mi valor a los demás", "valor": "Human Torch"},
                {"texto": "Ayudar a los que lo necesitan", "valor": "The Thing"},
            ]
        },
        {
            "pregunta": "Si tuvieras que elegir una habilidad, ¿cuál sería?",
            "opciones": [
                {"texto": "Estirarte y adaptarte a cualquier situación", "valor": "Mr. Fantastic"},
                {"texto": "Hacerte invisible y crear campos de fuerza", "valor": "Invisible Woman"},
                {"texto": "Volar y controlar el fuego", "valor": "Human Torch"},
                {"texto": "Una fuerza y resistencia inmensa", "valor": "The Thing"},
            ]
        }
    ]
}

# Diccionario con las definiciones de Machine Learning (claves en inglés)
ml_definitions = {
    "Iron Man": "El aprendizaje automático es como la armadura de Iron Man: un sistema que se adapta, aprende del entorno y mejora con cada batalla de datos. Tony lo usaría para anticipar amenazas antes de que ocurran.",
    "Captain America": "El aprendizaje automático es como el escudo del Capitán: sólido, confiable y formado por la experiencia. Aprende de los errores pasados para tomar decisiones justas en el futuro.",
    "Thor": "El aprendizaje automático es como el Mjolnir: poderoso y selectivo. Solo quien se entrene bien puede controlarlo, canalizando energía (datos) para generar decisiones certeras como un rayo.",
    "Hulk": "El aprendizaje automático tiene dos lados, como Hulk: uno racional durante el entrenamiento, y otro poderoso en la ejecución. La clave está en mantener el modelo estable y bajo control.",
    "Black Widow": "El aprendizaje automático es como una espía silenciosa: observa patrones ocultos, analiza conductas y actúa con precisión. Su fuerza no está en lo visible, sino en su inteligencia estratégica.",
    "Hawkeye": "El aprendizaje automático es como la puntería de Hawkeye: mientras más datos se usen correctamente, más precisas serán las predicciones. Es cuestión de afinar el entrenamiento y apuntar bien.",
    "Wanda Maximoff": "El aprendizaje automático puede alterar la realidad de los datos como la magia del caos: poderoso y creativo, pero si no se controla bien, puede generar consecuencias inesperadas.",
    "Star-Lord": "El aprendizaje automático es una mezcla caótica pero eficaz: toma datos de múltiples fuentes, los une con estilo y genera soluciones inesperadas. La creatividad es parte del proceso.",
    "Gamora": "El aprendizaje automático es disciplinado y directo, como Gamora. Elimina el ruido, identifica patrones útiles y ejecuta acciones con precisión quirúrgica.",
    "Drax": "El aprendizaje automático es literal como Drax: lo que observa, lo aprende. No entiende metáforas, pero sí repeticiones y comportamientos constantes que convierten en predicciones claras.",
    "Rocket Raccoon": "El aprendizaje automático es ingeniería creativa: como Rocket, desmonta, construye y transforma datos en herramientas funcionales. Lo técnico se convierte en genio puro.",
    "Groot": "El aprendizaje automático comienza simple, pero crece con el tiempo: como Groot, aprende del entorno y se fortalece, desarrollando conexiones sólidas para proteger decisiones futuras.",
    "Wolverine": "El aprendizaje automático se regenera con cada error: aprende de los fallos, se adapta al daño (datos erróneos) y vuelve más fuerte. No olvida, pero evoluciona constantemente.",
    "Professor X": "El aprendizaje automático es como la telepatía: sin contacto físico, explora profundamente los datos, detecta patrones ocultos y construye decisiones que parecen leídas de una mente.",
    "Magneto": "El aprendizaje automático es manipulación poderosa: como el control magnético de Magneto, puede moldear decisiones a gran escala, pero necesita un propósito bien definido para no volverse destructivo.",
    "Jean Grey": "El aprendizaje automático tiene un enorme poder como Jean Grey: si se controla, es útil y brillante; si se desborda, como la Fuerza Fénix, puede causar sobreajuste o interpretaciones peligrosas.",
    "Storm": "El aprendizaje automático es como controlar el clima: percibe el ambiente, detecta cambios y genera acciones que mantienen el equilibrio. La adaptación es su mayor fortaleza.",
    "Mr. Fantastic": "El aprendizaje automático es elasticidad intelectual: se adapta a problemas complejos, se estira a nuevas soluciones y resuelve desafíos multidimensionales con lógica avanzada.",
    "Invisible Woman": "El aprendizaje automático es lo invisible pero esencial: construye campos protectores alrededor de decisiones, detecta lo que no se ve y filtra lo irrelevante para mantener la estabilidad.",
    "Human Torch": "El aprendizaje automático puede encenderse con intensidad: rápido, impresionante, y a veces incontrolable si no se ajusta bien. Su brillo depende del manejo correcto del modelo.",
    "The Thing": "El aprendizaje automático es una roca firme: robusto, confiable y directo. No siempre es elegante, pero una vez entrenado, cumple su función con fuerza imparable."
}

@app.route('/')
def home():
    return render_template('index.html', categories=quiz_data.keys())

@app.route('/get_questions/<category>')
def get_questions(category):
    if category in quiz_data:
        return jsonify(quiz_data[category])
    return jsonify({"error": "Categoría no encontrada"}), 404

@app.route('/predict_hero', methods=['POST'])
def predict_hero():
    answers = request.json['answers']
    scores = {}

    for answer in answers:
        hero_id = answer['hero']
        scores[hero_id] = scores.get(hero_id, 0) + 1

    # Encontrar al héroe con la puntuación más alta
    predicted_hero = max(scores, key=scores.get)
    
    # Obtener la definición de ML para el héroe predicho
    ml_definition = ml_definitions.get(predicted_hero, "No se encontró una definición para este héroe.")

    return jsonify({"hero": predicted_hero, "ml_definition": ml_definition})

if __name__ == '__main__':
    app.run(debug=True)