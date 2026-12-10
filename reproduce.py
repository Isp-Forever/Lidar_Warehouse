"""Воспроизвести сигналы, расчёты и рисунки комплектного модельного эксперимента."""
import simulate
import analysis
import validate_model
import figures

if __name__ == '__main__':
    simulate.run()
    analysis.run()
    _, metrics = validate_model.run()
    figures.run()
    print('Проверочные проходы, центр и края:', metrics['center_edge'])
    print('Таблицы, JSON и рисунки находятся в results/')
