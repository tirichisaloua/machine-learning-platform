"""
Module d'exportation des résultats
Exporte les résultats, graphiques et modèles dans différents formats
"""

import os
import pandas as pd
import numpy as np
import joblib
import base64
from io import BytesIO
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT


class ExportManager:
    """Gère l'exportation des résultats ML dans différents formats"""
    
    def __init__(self, export_folder='exports'):
        self.export_folder = export_folder
        os.makedirs(self.export_folder, exist_ok=True)
        os.makedirs(os.path.join(self.export_folder, 'models'), exist_ok=True)
        os.makedirs(os.path.join(self.export_folder, 'images'), exist_ok=True)
        os.makedirs(os.path.join(self.export_folder, 'reports'), exist_ok=True)
    
    def export_results_csv(self, results, filename=None):
        """
        Exporte les résultats numériques en CSV
        
        Parameters:
        -----------
        results : dict
            Résultats de l'entraînement
        filename : str, optional
            Nom du fichier
            
        Returns:
        --------
        str : Chemin du fichier créé
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"results_{results.get('model_name', 'model')}_{timestamp}.csv"
        
        filepath = os.path.join(self.export_folder, filename)
        
        # Créer un DataFrame avec les résultats
        export_data = {
            'Metric': [],
            'Value': []
        }
        
        # Ajouter les métriques
        metrics = results.get('metrics', {})
        for metric_name, metric_value in metrics.items():
            export_data['Metric'].append(metric_name)
            export_data['Value'].append(metric_value)
        
        # Ajouter les informations du modèle
        export_data['Metric'].extend(['model_name', 'problem_type', 'test_size'])
        export_data['Value'].extend([
            results.get('model_name', 'N/A'),
            results.get('problem_type', 'N/A'),
            results.get('test_size', 'N/A')
        ])
        
        df = pd.DataFrame(export_data)
        df.to_csv(filepath, index=False)
        
        return filepath
    
    def export_results_excel(self, results, filename=None):
        """
        Exporte les résultats en Excel avec plusieurs onglets
        
        Parameters:
        -----------
        results : dict
            Résultats de l'entraînement
        filename : str, optional
            Nom du fichier
            
        Returns:
        --------
        str : Chemin du fichier créé
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"results_{results.get('model_name', 'model')}_{timestamp}.xlsx"
        
        filepath = os.path.join(self.export_folder, filename)
        
        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            # Onglet 1: Métriques
            metrics_data = {
                'Metric': list(results.get('metrics', {}).keys()),
                'Value': list(results.get('metrics', {}).values())
            }
            df_metrics = pd.DataFrame(metrics_data)
            df_metrics.to_excel(writer, sheet_name='Metrics', index=False)
            
            # Onglet 2: Prédictions vs Réelles
            if 'y_test' in results and 'y_pred' in results:
                predictions_data = {
                    'y_test': results['y_test'],
                    'y_pred': results['y_pred']
                }
                df_predictions = pd.DataFrame(predictions_data)
                df_predictions.to_excel(writer, sheet_name='Predictions', index=False)
            
            # Onglet 3: Informations
            info_data = {
                'Parameter': ['Model Name', 'Problem Type', 'Test Size', 'Date'],
                'Value': [
                    results.get('model_name', 'N/A'),
                    results.get('problem_type', 'N/A'),
                    results.get('test_size', 'N/A'),
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ]
            }
            df_info = pd.DataFrame(info_data)
            df_info.to_excel(writer, sheet_name='Info', index=False)
        
        return filepath
    
    def export_image(self, image_base64, filename=None):
        """
        Exporte une image base64 en PNG
        
        Parameters:
        -----------
        image_base64 : str
            Image encodée en base64
        filename : str, optional
            Nom du fichier
            
        Returns:
        --------
        str : Chemin du fichier créé
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"image_{timestamp}.png"
        
        filepath = os.path.join(self.export_folder, 'images', filename)
        
        # Décoder l'image base64
        image_data = base64.b64decode(image_base64)
        
        # Sauvegarder
        with open(filepath, 'wb') as f:
            f.write(image_data)
        
        return filepath
    
    def export_model(self, model, model_name, filename=None):
        """
        Exporte un modèle entraîné en .pkl
        
        Parameters:
        -----------
        model : trained model
            Modèle à sauvegarder
        model_name : str
            Nom du modèle
        filename : str, optional
            Nom du fichier
            
        Returns:
        --------
        str : Chemin du fichier créé
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{model_name}_{timestamp}.pkl"
        
        filepath = os.path.join(self.export_folder, 'models', filename)
        
        joblib.dump(model, filepath)
        
        return filepath
    
    def export_pdf_report(self, results, viz_images, dataset_info=None, filename=None):
        """
        Génère un rapport PDF complet
        
        Parameters:
        -----------
        results : dict
            Résultats de l'entraînement
        viz_images : dict
            Dictionnaire des images de visualisation
        dataset_info : dict, optional
            Informations sur le dataset
        filename : str, optional
            Nom du fichier
            
        Returns:
        --------
        str : Chemin du fichier créé
        """
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"report_{results.get('model_name', 'model')}_{timestamp}.pdf"
            
            filepath = os.path.join(self.export_folder, 'reports', filename)
            
            # Créer le document PDF
            doc = SimpleDocTemplate(filepath, pagesize=A4)
            story = []
            styles = getSampleStyleSheet()
            
            # Style personnalisé
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=24,
                textColor=colors.HexColor('#6366f1'),
                spaceAfter=30,
                alignment=TA_CENTER
            )
            
            # Titre
            story.append(Paragraph("Rapport d'Entraînement ML", title_style))
            story.append(Spacer(1, 0.2*inch))
            
            # Informations générales
            story.append(Paragraph("Informations Générales", styles['Heading2']))
            info_text = f"""
            <b>Modèle:</b> {results.get('model_name', 'N/A')}<br/>
            <b>Type de problème:</b> {results.get('problem_type', 'N/A')}<br/>
            <b>Taille du test:</b> {results.get('test_size', 'N/A')}<br/>
            <b>Date:</b> {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            """
            story.append(Paragraph(info_text, styles['Normal']))
            story.append(Spacer(1, 0.2*inch))
            
            # Métriques
            story.append(Paragraph("Métriques de Performance", styles['Heading2']))
            metrics = results.get('metrics', {})
            metrics_data = [['Métrique', 'Valeur']]
            for metric_name, metric_value in metrics.items():
                metrics_data.append([metric_name, f"{metric_value:.4f}" if isinstance(metric_value, (int, float)) else str(metric_value)])
            
            metrics_table = Table(metrics_data)
            metrics_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#6366f1')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#1e293b')),
                ('TEXTCOLOR', (0, 1), (-1, -1), colors.whitesmoke),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#334155'))
            ]))
            story.append(metrics_table)
            story.append(Spacer(1, 0.3*inch))
            
            # Visualisations
            if viz_images:
                story.append(Paragraph("Visualisations", styles['Heading2']))
                for viz_name, viz_base64 in viz_images.items():
                    try:
                        # Décoder et sauvegarder temporairement l'image
                        image_data = base64.b64decode(viz_base64)
                        temp_image_path = os.path.join(self.export_folder, 'images', f'temp_{viz_name}.png')
                        with open(temp_image_path, 'wb') as f:
                            f.write(image_data)
                        
                        # Ajouter l'image au PDF
                        img = Image(temp_image_path, width=6*inch, height=4*inch)
                        story.append(Paragraph(f"<b>{viz_name.replace('_', ' ').title()}</b>", styles['Heading3']))
                        story.append(img)
                        story.append(Spacer(1, 0.2*inch))
                        
                        # Supprimer l'image temporaire
                        os.remove(temp_image_path)
                    except Exception as e:
                        print(f"   Erreur ajout image {viz_name}: {e}")
                        continue
            
            # Commentaires automatiques
            story.append(PageBreak())
            story.append(Paragraph("Analyse et Commentaires", styles['Heading2']))
            comments = self._generate_automatic_comments(results)
            story.append(Paragraph(comments, styles['Normal']))
            
            # Construire le PDF
            doc.build(story)
            
            return filepath
        except ImportError:
            print("⚠️ reportlab non installé. Installation: pip install reportlab")
            return None
        except Exception as e:
            print(f"⚠️ Erreur génération PDF: {e}")
            return None
    
    def _generate_automatic_comments(self, results):
        """Génère des commentaires automatiques sur les résultats"""
        metrics = results.get('metrics', {})
        problem_type = results.get('problem_type', '')
        model_name = results.get('model_name', '')
        
        comments = f"<b>Analyse du modèle {model_name}</b><br/><br/>"
        
        if problem_type == 'classification':
            accuracy = metrics.get('accuracy', 0)
            f1 = metrics.get('f1_score', 0)
            
            if accuracy >= 0.9:
                comments += "✓ Excellente performance avec une accuracy élevée.<br/>"
            elif accuracy >= 0.7:
                comments += "✓ Bonne performance, mais il y a de la place pour amélioration.<br/>"
            else:
                comments += "⚠ Performance modérée. Considérer l'ajustement des hyperparamètres ou un autre modèle.<br/>"
            
            if f1 >= 0.8:
                comments += "✓ Le F1-score indique un bon équilibre entre précision et rappel.<br/>"
            else:
                comments += "⚠ Le F1-score suggère un déséquilibre entre précision et rappel.<br/>"
        
        elif problem_type == 'regression':
            r2 = metrics.get('r2_score', 0)
            rmse = metrics.get('rmse', float('inf'))
            
            if r2 >= 0.8:
                comments += "✓ Excellent ajustement du modèle aux données (R² élevé).<br/>"
            elif r2 >= 0.6:
                comments += "✓ Bon ajustement, mais certaines variations ne sont pas expliquées.<br/>"
            else:
                comments += "⚠ Ajustement modéré. Le modèle explique peu de variance.<br/>"
            
            comments += f"Le RMSE de {rmse:.2f} indique l'erreur moyenne des prédictions.<br/>"
        
        comments += "<br/><b>Recommandations:</b><br/>"
        comments += "• Essayer différents hyperparamètres pour améliorer les performances<br/>"
        comments += "• Considérer d'autres modèles pour comparaison<br/>"
        comments += "• Vérifier la qualité des données et le preprocessing<br/>"
        
        return comments
