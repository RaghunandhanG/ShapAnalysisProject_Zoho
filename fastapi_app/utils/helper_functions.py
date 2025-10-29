import shap
import matplotlib.pyplot as plt 
import base64
import io
import numpy as np


class ShapManager:

    def __init__(self, X_train, X_test, y_train, y_test, model):

        self.model = model
        self.X_train = X_test
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        self.explainer = shap.TreeExplainer(model, X_train)
        self.shap_values_shape = self.explainer(X_train.sample(1)).shape
        self.num_features = self.shap_values_shape[1]
        self.num_classes = self.shap_values_shape[2]
        self.class_names = {ind: cl for ind, cl in enumerate(model.classes_)}
        

    def plot_to_base64(self, fig):

        """Convert matplotlib figure to base64 string for HTML embedding"""
        img_buffer = io.BytesIO()
        fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=150)
        img_buffer.seek(0)
        img_str = base64.b64encode(img_buffer.getvalue()).decode()
    
        plt.close(fig)

        return img_str

    def getShapForSingleInstance(self, index=None, instance=None):
            
            if index is not None:
                instance = self.X_test.iloc[[index]]

            shap_values = self.explainer(instance)

        
            shap.initjs()
            
            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>SHAP Force Plots - Test Instance {index}</title>
                <meta charset="utf-8">
                {shap.getjs()}
                <style>
                    body {{
                        font-family: Arial, sans-serif;
                        margin: 20px;
                        background-color: #f5f5f5;
                    }}
                    .plot-container {{
                        background-color: white;
                        margin: 20px 0;
                        padding: 20px;
                        border-radius: 8px;
                        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                    }}
                    h1 {{
                        color: #333;
                        text-align: center;
                    }}
                    h2 {{
                        color: #666;
                        border-bottom: 2px solid #eee;
                        padding-bottom: 10px;
                    }}
                    h3 {{
                        color: #888;
                        margin-top: 20px;
                    }}
                    .instance-info {{
                        background-color: #e8f4fd;
                        padding: 15px;
                        border-radius: 5px;
                        margin-bottom: 20px;
                    }}
                    .waterfall-container {{
                        text-align: center;
                        margin: 20px 0;
                    }}
                    .waterfall-container img {{
                        max-width: 80%;
                        height: auto;
                        border: 1px solid #ddd;
                        border-radius: 4px;
                    }}
                </style>
            </head>
            <body>
                <h1>SHAP Force Plots for Test Instance {index}</h1>
                
                <div class="instance-info">
                    <h3>Instance Information:</h3>
                    <p><strong>Test Instance Index:</strong> {index}</p>
                    <p><strong>Number of Features:</strong> {self.num_features}</p>
                    <p><strong>Number of Classes:</strong> {self.num_features}</p>
                </div>
            """

            for class_idx in range(self.num_classes):

                html_content += f"""
                <div class="plot-container">
                    <h2>Class "{self.class_names[class_idx]}" Analysis</h2>
                    <h3>Force Plot</h3>
                """
                
                force_plot = shap.force_plot(
                    shap_values[0, :, class_idx], 
                    show=False
                )
                
                force_plot_html = force_plot._repr_html_()
                html_content += force_plot_html

                html_content += f"<h3>Waterfall Plot</h3>"
                html_content += '<div class="waterfall-container">'
                
                
                fig, ax = plt.subplots(figsize=(8, 5))  
                shap.plots.waterfall(shap_values[0, :, class_idx], show=False)
                print("PLOT - ", class_idx)
                
                img_str = self.plot_to_base64(plt.gcf())
                html_content += f'<img src="data:image/png;base64,{img_str}" alt="Waterfall Plot for Class {self.class_names[class_idx]}">'
                
                # except Exception as e:

                #     print(f"Error creating waterfall plot for class {class_idx}: {e}")
                #     html_content += f'<p>Error generating waterfall plot: {e}</p>'
                
                html_content += '</div>'
                html_content += "</div>"

            # Close the HTML
            html_content += """
            </body>
            </html>
            """
            
            # Save the complete HTML file
            # filename = f"complete_shap_analysis_instance_{index}.html"
            # with open(filename, "w", encoding="utf-8") as f:
            #     f.write(html_content)
            
            # print(f"Complete SHAP analysis saved to: {filename}")
            print(f"All {shap_values.shape[2]} class force plots are embedded in a single HTML file!")

            # returning the html content here 

            return html_content




    def getShapForMultipleInstances(self, start_index, stop_index, Top_n):

        instances = self.X_test.iloc[start_index: stop_index + 1, :]

        
        shap_values = self.explainer(instances)

        feature_importance = np.mean(np.abs(shap_values.values), axis=(0, 2))
        
        sorted_feature_indices = np.argsort(feature_importance)[::-1]
        
        top_feature_indices = sorted_feature_indices[:Top_n]
        top_feature_names = [instances.columns[i] for i in top_feature_indices]

        shap.initjs()
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>SHAP Analysis - Multiple Instances</title>
            <meta charset="utf-8">
            {shap.getjs()}
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    margin: 20px;
                    background-color: #f5f5f5;
                }}
                .plot-container {{
                    background-color: white;
                    margin: 20px 0;
                    padding: 20px;
                    border-radius: 8px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }}
                h1 {{
                    color: #333;
                    text-align: center;
                }}
                h2 {{
                    color: #666;
                    border-bottom: 2px solid #eee;
                    padding-bottom: 10px;
                }}
                h3 {{
                    color: #888;
                    margin-top: 20px;
                }}
                .plot-image {{
                    text-align: center;
                    margin: 20px 0;
                }}
                .plot-image img {{
                    max-width: 70%;
                    height: auto;
                    border: 1px solid #ddd;
                    border-radius: 4px;
                }}
                .features-list {{
                    background-color: #f9f9f9;
                    padding: 15px;
                    border-radius: 5px;
                    margin-top: 20px;
                }}
                .info-section {{
                    background-color: #e8f4fd;
                    padding: 15px;
                    border-radius: 5px;
                    margin-bottom: 20px;
                }}
                .importance-score {{
                    color: #666;
                    font-size: 0.9em;
                }}
            </style>
        </head>
        <body>
            <h1>SHAP Analysis for Multiple Instances</h1>
            
            <div class="info-section">
                <h3>Analysis Information:</h3>
                <p><strong>Number of Instances:</strong> {instances.shape[0]}</p>
                <p><strong>Total Features:</strong> {self.num_features}</p>
                <p><strong>Top Features for Analysis:</strong> {Top_n}</p>
                <p><strong>Number of Classes:</strong> {self.num_classes}</p>
            </div>
        """

        html_content += """
        <div class="plot-container">
            <h2>Summary Plot (All Features - All Classes)</h2>
            <div class="plot-image">
        """
        
        try:
            plt.figure(figsize=(10, 8))  

            shap.summary_plot(
                shap_values, 
                instances, 
                show=False
            )
            
            img_str = self.plot_to_base64(plt.gcf())
            html_content += f'<img src="data:image/png;base64,{img_str}" alt="Summary Plot for All Features">'
            
        except Exception as e:
            print(f"Error creating summary plot: {e}")
            html_content += f'<p>Error generating summary plot: {e}</p>'
        
        html_content += """
            </div>
        </div>
        """

        html_content += f"""
        <div class="plot-container features-list">
            <h2>Top {Top_n} Features (Ordered by Importance)</h2>
            <ol>
        """
        for i, (feature_name, importance) in enumerate(zip(top_feature_names, feature_importance[top_feature_indices])):
            html_content += f'<li>{feature_name} <span class="importance-score">(Importance: {importance:.4f})</span></li>'
        html_content += """
            </ol>
        </div>
        """


        html_content += """
        </body>
        </html>
        """

        # # Save the HTML content to a file
        # filename = "summary_multiple_instances.html"
        # with open(filename, "w", encoding="utf-8") as f:
        #     f.write(html_content)

        # print(f"Summary plot for all features saved to: {filename}")
        print(f"Top features by importance: {top_feature_names}")

        

        return html_content, top_feature_names
