import streamlit as st
import pandas as pd
import requests
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression 
import numpy as np

# --- 1. GLOBALE PAGINA CONFIGURATIE ---
st.set_page_config(page_title="RDW Gecombineerd Dashboard", layout="wide")

# --- 2. DATA INLAAD FUNCTIES (Geïsoleerd per pagina met caching) ---

@st.cache_data
def load_data_fuelconsump():
    url_fuel = "https://opendata.rdw.nl/resource/8ys7-d773.json?$limit=10000&$order=kenteken"
    df_fuel = pd.read_json(url_fuel)
    df_fuel = df_fuel[['kenteken', 'brandstof_omschrijving', 'brandstofverbruik_stad', 'brandstofverbruik_buiten']]
    df_fuel['brandstofverbruik_stad'] = pd.to_numeric(df_fuel['brandstofverbruik_stad'], errors='coerce')
    df_fuel['brandstofverbruik_buiten'] = pd.to_numeric(df_fuel['brandstofverbruik_buiten'], errors='coerce')
    df_fuel = df_fuel.dropna(subset=['brandstofverbruik_stad', 'brandstofverbruik_buiten']).copy()
    
    df_fuel['consumption_difference_city_hw'] = df_fuel['brandstofverbruik_stad'] - df_fuel['brandstofverbruik_buiten']
    
    url_vehicle = "https://opendata.rdw.nl/resource/m9d7-ebf2.json?$limit=10000&$order=kenteken"
    df_vehicle = pd.read_json(url_vehicle)
    df_vehicle = df_vehicle[['kenteken', 'merk', 'handelsbenaming', 'massa_ledig_voertuig']]
    df_vehicle['massa_ledig_voertuig'] = pd.to_numeric(df_vehicle['massa_ledig_voertuig'], errors='coerce')
    
    df_combined = pd.merge(df_fuel, df_vehicle, on='kenteken', how='inner')
    df_combined = df_combined.dropna(subset=['massa_ledig_voertuig'])
    df_combined = df_combined[df_combined['massa_ledig_voertuig'] < 5000]
    return df_combined

@st.cache_data
def load_data_co2_dashboard():
    urlJ = "https://opendata.rdw.nl/resource/8ys7-d773.json?$select=kenteken,brandstof_omschrijving,co2_uitstoot_gecombineerd,co2_uitstoot_gewogen,emissiecode_omschrijving,uitstoot_deeltjes_licht&$limit=100000"
    response = requests.get(urlJ)
    response.raise_for_status()
    df = pd.DataFrame(response.json())
    
    numeriek = ["co2_uitstoot_gecombineerd", "co2_uitstoot_gewogen", "uitstoot_deeltjes_licht"]
    df[numeriek] = df[numeriek].apply(pd.to_numeric, errors="coerce")
    
    df = df.dropna(subset=["brandstof_omschrijving", "co2_uitstoot_gecombineerd"])
    return df

@st.cache_data
def load_data_blog():
    url = "https://opendata.rdw.nl/resource/8ys7-d773.json?$limit=100000"
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        df = pd.DataFrame(response.json())
    except Exception as e:
        return pd.DataFrame()

    gewenste_kolommen = ['kenteken', 'brandstof_omschrijving', 'brandstofverbruik_buiten', 'brandstofverbruik_gecombineerd', 'brandstofverbruik_stad', 'co2_uitstoot_gecombineerd', 'geluidsniveau_rijdend', 'geluidsniveau_stationair']
    beschikbaar = [col for col in gewenste_kolommen if col in df.columns]
    df = df[beschikbaar]

    numeric_cols = ['brandstofverbruik_buiten', 'brandstofverbruik_gecombineerd', 'brandstofverbruik_stad', 'co2_uitstoot_gecombineerd', 'geluidsniveau_rijdend', 'geluidsniveau_stationair']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['brandstof_omschrijving'])

    def clean_fuel_type(desc):
        desc_lower = desc.lower()
        if 'benzine' in desc_lower or 'petrol' in desc_lower: return 'Benzine'
        elif 'diesel' in desc_lower: return 'Diesel'
        elif 'lpg' in desc_lower: return 'LPG'
        elif 'cng' in desc_lower or 'aardgas' in desc_lower: return 'Aardgas'
        elif 'elektrisch' in desc_lower or 'electric' in desc_lower or 'bev' in desc_lower: return 'Elektrisch'
        elif 'hybride' in desc_lower or 'hybrid' in desc_lower: return 'Hybride'
        elif 'waterstof' in desc_lower or 'hydrogen' in desc_lower: return 'Waterstof'
        else: return 'Overig'

    df['brandstof_type'] = df['brandstof_omschrijving'].apply(clean_fuel_type)
    return df

@st.cache_data
def load_data_prijs_dashboard():
    url_vehicle = "https://opendata.rdw.nl/resource/m9d7-ebf2.json?$limit=5000&$order=kenteken"
    response_v = requests.get(url_vehicle)
    df_v = pd.DataFrame(response_v.json())
    
    url_fuel = "https://opendata.rdw.nl/resource/8ys7-d773.json?$limit=5000&$order=kenteken"
    response_f = requests.get(url_fuel)
    df_f = pd.DataFrame(response_f.json())
    
    if not df_f.empty and 'brandstof_omschrijving' in df_f.columns:
        df_f = df_f[['kenteken', 'brandstof_omschrijving']]
    else:
        df_f = pd.DataFrame(columns=['kenteken', 'brandstof_omschrijving'])
        
    df = pd.merge(df_v, df_f, on='kenteken', how='inner')
    df['massa_ledig_voertuig'] = pd.to_numeric(df['massa_ledig_voertuig'], errors='coerce')
    df['catalogusprijs'] = pd.to_numeric(df['catalogusprijs'], errors='coerce')
    df['datum_eerste_toelating'] = pd.to_datetime(df['datum_eerste_toelating'], format='%Y%m%d', errors='coerce')
    df['bouwjaar'] = df['datum_eerste_toelating'].dt.year
    
    def add_fuel_icon(brandstof):
        b_lower = str(brandstof).lower()
        if 'benzine' in b_lower: return 'Benzine'
        elif 'diesel' in b_lower: return 'Diesel'
        elif 'elektriciteit' in b_lower or 'elektrisch' in b_lower: return 'Elektrisch'
        elif 'hybride' in b_lower: return 'Hybride'
        elif 'lpg' in b_lower: return 'LPG'
        else: return f'{str(brandstof).capitalize()}'
 
    if 'brandstof_omschrijving' in df.columns:
        df['brandstof_omschrijving'] = df['brandstof_omschrijving'].apply(add_fuel_icon)
        
    return df.dropna(subset=['massa_ledig_voertuig', 'catalogusprijs', 'bouwjaar', 'merk', 'brandstof_omschrijving', 'voertuigsoort'])


# --- 3. FUNCTIES VOOR ELKE PAGINA ---

def show_fuelconsump():
    df = load_data_fuelconsump()
    
    st.sidebar.header("Filteren op:")
    st.sidebar.markdown("Pas deze filters aan om zelf met de uitkomsten te spelen.")

    populaire_merken = ['VOLKSWAGEN', 'TOYOTA', 'RENAULT', 'PEUGEOT', 'KIA', 'NISSAN', 'VOLVO', 'FORD']
    beschikbare_merken = sorted(df['merk'].unique().tolist())
    standaard_merken = [m for m in populaire_merken if m in beschikbare_merken]

    selected_brands = st.sidebar.multiselect("Selecteer Automerk(en):", options=beschikbare_merken, default=standaard_merken)

    all_fuels = df['brandstof_omschrijving'].unique().tolist()
    selected_fuels = []
    for fuel in all_fuels:
        is_default = True if fuel == 'Benzine' else False
        if st.sidebar.checkbox(fuel, value=is_default):
            selected_fuels.append(fuel)

    min_weight = int(df['massa_ledig_voertuig'].min())
    max_weight = int(df['massa_ledig_voertuig'].max())
    selected_weight = st.sidebar.slider("Selecteer Gewicht (kg):", min_value=min_weight, max_value=max_weight, value=(min_weight, max_weight))

    df_filtered = df[
        (df['merk'].isin(selected_brands)) &
        (df['brandstof_omschrijving'].isin(selected_fuels)) &
        (df['massa_ledig_voertuig'] >= selected_weight[0]) &
        (df['massa_ledig_voertuig'] <= selected_weight[1])
    ]

    st.title("De Strijd in de Stad: Lichte Stadsauto vs. Zware SUV.")
    st.markdown("""
    **Door de trend van steeds grotere en zwaardere auto's, betalen we in de stad de hoofdprijs bij de pomp.** In deze data-analyse onderzoeken we het daadwerkelijke brandstofverbruik van de populairste auto's in Nederland. Onze hypothese: *Een zware auto wordt in stadsverkeer (veel optrekken en afremmen) wiskundig gezien véél harder afgestraft op het verbruik dan een kleine, lichte stadsauto.*

    **De feiten:**
    "Een nieuwe auto in Nederland is gemiddeld dik 300 kilo zwaarder dan 8 jaar geleden." Het gemiddelde gewicht van een personenauto in Nederland steeg van 1.224 kg (in 2016) naar maar liefst 1.554 kg (in 2024). Dat is een toename van 27%.
    (Bron: AutoWeek / CBS)"
    """)

    col1, col2 = st.columns(2)
    with col1:
        try:
            st.image("aygo.png", caption="De Lichte Stadsauto Toyota Aygo, ± 900 kg)", use_container_width=True)
        except:
            st.info("Plaatje aygo.png niet gevonden in map.")
    with col2:
        try:
            st.image("XC90.png", caption="De Zware SUV (bijv. Volvo XC90, ± 2005+ kg)", use_container_width=True)
        except:
            st.info("Plaatje XC90.png niet gevonden in map.")
        
    st.divider()

    st.header("1. De Nulmeting: Verbruik in de Stad vs. op de Snelweg")
    st.markdown("Voordat we naar de invloed van het autogewicht kijken, is het belangrijk om het grote plaatje te begrijpen. In de onderstaande grafiek zien we de **baseline**: het gemiddelde verbruik in de stad vergeleken met daarbuiten. Je ziet in één oogopslag dat de stad altijd meer energie kost, ongeacht je brandstoftype.")

    if not df_filtered.empty:
        df_mean = df_filtered.groupby('brandstof_omschrijving')[['brandstofverbruik_stad', 'brandstofverbruik_buiten']].mean().reset_index()
        fig_bar = px.bar(
            df_mean, x='brandstof_omschrijving', y=['brandstofverbruik_stad', 'brandstofverbruik_buiten'], barmode='group',
            labels={'value': 'Verbruik (L/100km)', 'brandstof_omschrijving': 'Brandstof', 'variable': 'Locatie'},
            color_discrete_sequence=['#1f77b4', '#ff7f0e']
        )
        newnames = {'brandstofverbruik_stad': 'Stadsverbruik', 'brandstofverbruik_buiten': 'Snelwegverbruik'}
        fig_bar.for_each_trace(lambda t: t.update(name=newnames[t.name]))
        st.plotly_chart(fig_bar, use_container_width=True)

        st.header("2. De Diepgaande Analyse: De Prijs van Gewicht")
        st.markdown("""
        Nu we weten dat de stad onzuiniger is, gaan we onze hypothese testen. In de onderstaande spreidingsdiagram is elk puntje een auto op de Nederlandse weg. 
        * **Horizontale as:** Hoe zwaar is de auto?
        * **Verticale as:** Hoeveel extra liter (per 100km) verbruikt hij in de stad ten opzichte van de snelweg?
        
        Let vooral op de voorspellende trendlijn (OLS regressie). Deze stijgende lijn bewijst glashard: **hoe zwaarder je auto, hoe groter de verbruiksstraf in de stad.**
        """)

        fig_scatter = px.scatter(
            df_filtered, 
            x='massa_ledig_voertuig', 
            y='consumption_difference_city_hw', 
            color='brandstof_omschrijving', 
            hover_data=['merk', 'handelsbenaming'], 
            trendline="ols",
            labels={
                'massa_ledig_voertuig': 'Voertuiggewicht (kg)', 
                'consumption_difference_city_hw': 'Extra Stadsverbruik (L/100km)', 
                'brandstof_omschrijving': 'Brandstof', 
                'merk': 'Merk', 
                'handelsbenaming': 'Model'
            },
            opacity=0.6,
            color_discrete_map={
                'Benzine': '#00BFFF',  
                'Diesel': '#FF4500',   
                'Hybride': '#32CD32',  
                'LPG': '#FF1493'       
            }
        )
        fig_scatter.update_traces(marker=dict(size=5))
 
        fig_scatter.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.3)", line_width=1)

        fig_scatter.add_vrect(
            x0=700, x1=1100, # De Lichte Zone
            fillcolor="#00BFFF", opacity=0.05, layer="below", line_width=0,
            annotation_text="Lichte Stadsauto's", annotation_position="top left", 
            annotation_font_color="rgba(255,255,255,0.5)"
        )
        fig_scatter.add_vrect(
            x0=1500, x1=2500, # De Zware Zone
            fillcolor="#FF4500", opacity=0.05, layer="below", line_width=0,
            annotation_text="Zware SUV's", annotation_position="top right",
            annotation_font_color="rgba(255,255,255,0.5)"
        )

        fig_scatter.add_annotation(
            x=1350, y=0.1, 
            text="Hybride auto's heffen<br>de stadsstraf op", 
            showarrow=True, arrowhead=2, ax=0, ay=-50, 
            font=dict(color="white", size=12), 
            bgcolor="rgba(0,0,0,0)", 
            borderwidth=0, 
            arrowcolor="white" 
        )

        st.plotly_chart(fig_scatter, use_container_width=True)

        st.subheader("Conclusie")
        st.success("Onze hypothese klopt. Woon je in de stad en rijd je een zware SUV in plaats van een kleine stadsauto? Dan betaal je de hoofdprijs bij de pomp, juist op de momenten dat je van stoplicht naar stoplicht rijdt.")
        st.divider()
        
        with st.expander("Bonus: De Grootste en Kleinste 'Stads-Straf'"):
            col_qa1, col_qa2 = st.columns(2)
            with col_qa1:
                st.markdown("**🚨 De Top 5 Grootste Verliezers (Grootste verschil)**")
                top_verliezers = df_filtered.sort_values(by='consumption_difference_city_hw', ascending=False).head(5)
                st.dataframe(top_verliezers[['merk', 'handelsbenaming', 'massa_ledig_voertuig', 'consumption_difference_city_hw']], hide_index=True)
            with col_qa2:
                st.markdown("**🏆 De Top 5 Stadskampioenen (Kleinste verschil)**")
                top_winnaars = df_filtered.sort_values(by='consumption_difference_city_hw', ascending=True).head(5)
                st.dataframe(top_winnaars[['merk', 'handelsbenaming', 'massa_ledig_voertuig', 'consumption_difference_city_hw']], hide_index=True)
        
        with st.expander("Klik hier om de ruwe RDW-data te bekijken"):
            st.dataframe(df_filtered)
    else:
        st.warning("Geen data gevonden voor deze specifieke filters. Pas de filters in de linkerkolom aan.")

def toon_co2_dashboard():
    df_analysis = load_data_co2_dashboard()
    
    st.sidebar.header("Verken de Uitstoot")
    st.sidebar.markdown("Pas de filters aan om te zien hoe verschillende voertuiggroepen presteren.")

    all_fuels = sorted(df_analysis["brandstof_omschrijving"].unique().tolist())
    selected_fuels = st.sidebar.multiselect(
        "Selecteer Brandstoftype(s):", 
        options=all_fuels, 
        default=["Benzine", "Diesel"] if "Benzine" in all_fuels else all_fuels[:2]
    )

    all_emissions = sorted(df_analysis["emissiecode_omschrijving"].dropna().unique().tolist())
    selected_emissions = st.sidebar.multiselect(
        "Selecteer Emissieklasse:", 
        options=all_emissions, 
        default=all_emissions
    )

    df_filtered = df_analysis[
        (df_analysis["brandstof_omschrijving"].isin(selected_fuels)) &
        (df_analysis["emissiecode_omschrijving"].isin(selected_emissions))
    ]

    st.title("De Onzichtbare Prijs: CO₂ en Fijnstof op de Nederlandse Weg")
    st.markdown("""
    **Stoten moderne auto's echt minder uit, of verschuiven we het probleem alleen maar?** In deze data-analyse duiken we in de officiële RDW-cijfers. We onderzoeken de relatie tussen broeikasgassen (CO₂) en de deeltjesuitstoot (fijnstof) die onze luchtkwaliteit direct beïnvloedt. 

    Onze focus ligt op de vraag: *Is een lage CO₂-uitstoot een garantie voor een 'schone' auto?*
    """)

    st.divider()

    st.header("1. De Brandstof-Paradox")
    st.markdown("""
    Voordat we de diepte in gaan, kijken we naar het gemiddelde. Niet elke brandstof is gelijk als het gaat om CO₂. 
    In onderstaande grafiek zie je de spreiding van de gecombineerde uitstoot per brandstofcategorie.
    """)

    if not df_filtered.empty:
        fig_box = px.box(
            df_filtered,
            x="brandstof_omschrijving",
            y="co2_uitstoot_gecombineerd",
            color="brandstof_omschrijving",
            title="Spreiding CO₂-uitstoot per Brandstof",
            labels={
                "co2_uitstoot_gecombineerd": "CO₂ Gecombineerd (g/km)",
                "brandstof_omschrijving": "Brandstof"
            },
        )
        st.plotly_chart(fig_box, use_container_width=True)

        st.header("2. De Samenhang: CO₂ vs. Deeltjes")
        st.markdown("""
        Bestaat er een lineair verband tussen de hoeveelheid CO₂ die een auto uitstoot en de hoeveelheid fijnstof (deeltjes)? 
        
        * **Horizontale as:** CO₂ uitstoot (g/km)
        * **Verticale as (Logaritmisch):** Uitstoot deeltjes (licht)
        
        De trendlijn laat zien of 'zuiniger' rijden ook direct betekent dat er minder deeltjes in de lucht komen.
        """)

        df_scatter = df_filtered.dropna(subset=["co2_uitstoot_gecombineerd", "uitstoot_deeltjes_licht"])
        
        if not df_scatter.empty:
            fig_scatter = px.scatter(
                df_scatter,
                x="co2_uitstoot_gecombineerd",
                y="uitstoot_deeltjes_licht",
                color="emissiecode_omschrijving",
                trendline="ols",
                title="Relatie tussen CO₂ en Deeltjesuitstoot",
                labels={
                    "co2_uitstoot_gecombineerd": "CO₂ Gecombineerd (g/km)",
                    "uitstoot_deeltjes_licht": "Deeltjesuitstoot (Licht)",
                    "emissiecode_omschrijving": "Emissieklasse"
                },
                log_y=True,
                opacity=0.3
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

            corr = df_scatter[["co2_uitstoot_gecombineerd", "uitstoot_deeltjes_licht"]].corr().iloc[0,1]
            
            col_metric, col_text = st.columns([1, 2])
            with col_metric:
                st.metric("Correlatiecoëfficiënt (r)", round(corr, 3))
            
            with col_text:
                if abs(corr) >= 0.7: interpretatie = "Er is een **sterk** verband tussen CO₂ en fijnstof."
                elif abs(corr) >= 0.4: interpretatie = "Er is een **matig** verband; andere factoren spelen een grote rol."
                else: interpretatie = "Er is **vrijwel geen** direct verband tussen CO₂ en deeltjesuitstoot."
                
                st.write(f"**Wat betekent dit?** {interpretatie}")

            st.divider()
            st.subheader("Conclusie van het onderzoek")
            if corr < 0.3:
                st.info("Uit de data blijkt dat een lage CO₂-uitstoot niet automatisch betekent dat een voertuig minder deeltjes uitstoot. Dit benadrukt het belang van emissiecodes en filtersystemen bovenop enkel brandstofverbruik.")
            else:
                st.success("De data bevestigt: voertuigen die efficiënter zijn in hun CO₂-uitstoot, presteren over het algemeen ook beter op het gebied van fijnstof.")

        with st.expander("Bekijk de ruwe geanalyseerde data"):
            st.dataframe(df_filtered)

    else:
        st.warning("Geen data gevonden voor deze filters. Probeer een andere brandstof of emissieklasse.")

def toon_duurzaamheid_blog():
    df = load_data_blog()
    if df.empty:
        st.warning("Geen data beschikbaar.")
        st.stop()

    st.sidebar.header("Filteren op:")
    st.sidebar.markdown("Pas de filters aan om het verhaal met andere voertuiggroepen te bekijken.")

    types = sorted(df['brandstof_type'].unique())
    gewenste_defaults = ['Benzine', 'Diesel', 'Hybride']
    beschikbare_defaults = [t for t in gewenste_defaults if t in types]
    if not beschikbare_defaults: beschikbare_defaults = [types[0]] if types else []

    gekozen_types = st.sidebar.multiselect("Selecteer Brandstoftype(n):", options=types, default=beschikbare_defaults)

    filtered_df = df[df['brandstof_type'].isin(gekozen_types)]
    
    st.title("De Cijfers Achter onze Uitlaat: Een RDW-Analyse")
    st.markdown("""
    **Mobiliteit is altijd in beweging.** We horen veel over de transitie naar elektrisch rijden en de strijd tegen $CO_2$-uitstoot, maar wat zeggen de harde cijfers van de RDW ons eigenlijk? 
    In dit blog duiken we diep in de gegevens van duizenden voertuigen. We onderzoeken niet alleen wat we verbruiken, maar ook de onzichtbare impact op onze leefomgeving in de vorm van geluid en emissies.
    """)
    st.divider()

    st.header("1. De Verdeling: Wat rijdt er op onze wegen?")
    st.markdown(f"Voordat we naar de uitstoot kijken, moeten we weten wie de hoofdrolspelers zijn. Op basis van je huidige selectie kijken we naar **{len(filtered_df)} voertuigen**. In de onderstaande grafiek zien we hoe het aandeel van de verschillende brandstoftypen is verdeeld.")

    counts = filtered_df['brandstof_type'].value_counts().reset_index()
    counts.columns = ['brandstof', 'aantal']
    fig_pie = px.pie(counts, values='aantal', names='brandstof', hole=0.3, title="Aandeel per brandstoftype")
    st.plotly_chart(fig_pie, use_container_width=True)
    st.divider()

    st.header("2. Efficiëntie en Milieu-impact")
    st.markdown("De grote vraag is natuurlijk: hoe verhouden verbruik en uitstoot zich tot elkaar? Het is algemeen bekend dat een hoger verbruik leidt tot meer emissies, maar de spreiding binnen de verschillende brandstofgroepen vertelt het echte verhaal over technologische vooruitgang.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Brandstofverbruik per type")
        if 'brandstofverbruik_gecombineerd' in filtered_df.columns and filtered_df['brandstofverbruik_gecombineerd'].notna().any():
            fig_box = px.box(filtered_df, x='brandstof_type', y='brandstofverbruik_gecombineerd', color='brandstof_type', labels={'brandstof_type': 'Brandstoftype', 'brandstofverbruik_gecombineerd': 'Verbruik (l/100km)'})
            st.plotly_chart(fig_box, use_container_width=True)
        else:
            st.info("Geen verbruiksdata beschikbaar")

    with col2:
        st.subheader("$CO_2$-uitstoot vs. Verbruik")
        if ('co2_uitstoot_gecombineerd' in filtered_df.columns and 'brandstofverbruik_gecombineerd' in filtered_df.columns):
            
            df_plot = filtered_df[filtered_df['co2_uitstoot_gecombineerd'] < 600]

            fig_scatter = px.scatter(
                df_plot, 
                x='brandstofverbruik_gecombineerd', 
                y='co2_uitstoot_gecombineerd', 
                color='brandstof_type', 
                hover_name='kenteken', 
                trendline='ols', 
                opacity=0.4, 
                color_discrete_map={
                    'Benzine': '#00BFFF',  
                    'Diesel': '#FF4500',   
                    'Hybride': '#32CD32'  
                },
                labels={
                    'brandstofverbruik_gecombineerd': 'Verbruik (l/100km)', 
                    'co2_uitstoot_gecombineerd': 'CO₂ (g/km)'
                }
            )
            
            fig_scatter.update_traces(marker=dict(size=4))

            st.plotly_chart(fig_scatter, use_container_width=True)

    st.divider()

    st.header("3. Geluid: De Onzichtbare Factor")
    st.markdown("Duurzaamheid gaat over meer dan alleen luchtkwaliteit. Geluidsoverlast in stedelijke gebieden is een groeiend probleem. Hieronder vergelijken we hoe luidruchtig de verschillende technologieën werkelijk zijn tijdens het rijden en bij stilstand.")

    if 'geluidsniveau_rijdend' in filtered_df.columns and filtered_df['geluidsniveau_rijdend'].notna().any():
        geluid_df = filtered_df.groupby('brandstof_type').agg({'geluidsniveau_rijdend': 'mean', 'geluidsniveau_stationair': 'mean'}).reset_index()
        fig_geluid = px.bar(geluid_df, x='brandstof_type', y=['geluidsniveau_rijdend', 'geluidsniveau_stationair'], labels={'value': 'dB(A)', 'brandstof_type': 'Brandstoftype', 'variable': 'Meetsoort'}, barmode='group', title="Gemiddeld geluidsniveau per categorie")
        st.plotly_chart(fig_geluid, use_container_width=True)

    st.divider()

    st.header("4. De Toekomst Voorspellen")
    st.markdown("Kunnen we op basis van het verbruik nauwkeurig voorspellen wat de uitstoot van een auto zal zijn? Met behulp van een **Random Forest Regressor** hebben we een model getraind op de RDW-data. Test het hieronder zelf: vul een verbruik in en zie wat het model voorspelt.")

    ml_df = filtered_df[['brandstofverbruik_gecombineerd', 'co2_uitstoot_gecombineerd']].dropna()

    if len(ml_df) > 20:
        X = ml_df[['brandstofverbruik_gecombineerd']]
        y = ml_df['co2_uitstoot_gecombineerd']
        
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)

        col_inp, col_metr = st.columns([1, 1])
        with col_inp:
            test_verbruik = st.number_input("Voer theoretisch verbruik in (l/100km):", 0.0, 30.0, 7.0, 0.1)
        with col_metr:
            voorspelling = model.predict([[test_verbruik]])
            st.metric("Voorspelde $CO_2$-uitstoot:", f"{voorspelling[0]:.1f} g/km")
    else:
        st.warning("Onvoldoende complete data (verbruik + uitstoot) om een voorspelling te doen voor deze selectie.")

    st.divider()
    st.subheader("Conclusie")
    st.success("De data laat een duidelijk patroon zien: de relatie tussen wat we in onze tank stoppen en wat er aan de achterkant uitkomt is onvermijdelijk. Door deze trends te analyseren, kunnen we niet alleen betere individuele keuzes maken, maar ook begrijpen waarom de transitie naar alternatieve brandstoffen zo essentieel is voor onze leefomgeving.")

    with st.expander("Klik hier om de ruwe data achter dit onderzoek te bekijken"):
        st.dataframe(filtered_df.head(100))

def toon_prijs_dashboard():
    df = load_data_prijs_dashboard()
    
    st.sidebar.header("Dashboard Filters")
    min_m = int(df['massa_ledig_voertuig'].min())
    max_m = int(df['massa_ledig_voertuig'].max())
    massa_range = st.sidebar.slider("Selecteer Massa Range (kg)", min_m, max_m, (1000, 2000), key='massa_slider_prijs')
    
    soorten = sorted(df['voertuigsoort'].unique())
    gekozen_soort = st.sidebar.selectbox("Kies Voertuigsoort", soorten, key='soort_prijs')
    
    # Lijst met merken voor de gekozen soort opbouwen, en 'Alle merken' toevoegen
    merken = sorted(df[df['voertuigsoort'] == gekozen_soort]['merk'].unique())
    merken.insert(0, "Alle merken")
    
    gekozen_merk = st.sidebar.selectbox("Kies Merk", merken, key='merk_prijs')
    
    # Filteren op basis van 'Alle merken' of een specifiek merk
    if gekozen_merk == "Alle merken":
        filtered_df = df[
            (df['massa_ledig_voertuig'].between(*massa_range)) &
            (df['voertuigsoort'] == gekozen_soort)
        ]
    else:
        filtered_df = df[
            (df['massa_ledig_voertuig'].between(*massa_range)) &
            (df['merk'] == gekozen_merk) &
            (df['voertuigsoort'] == gekozen_soort)
        ]
    
    st.title("RDW Voertuig Dashboard: Prijs vs. Gewicht")
    st.markdown(f"**Huidige selectie:** {gekozen_merk} ({gekozen_soort}) | **Aantal voertuigen:** {len(filtered_df)}")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Visualisatie: Prijs vs. Gewicht")
        # px.scatter: hover data is nu specifiek geconfigureerd
        fig = px.scatter(filtered_df,
                         x='massa_ledig_voertuig',
                         y='catalogusprijs',
                         color='brandstof_omschrijving', 
                         hover_data={
                             'merk': True,
                             'brandstof_omschrijving': False, # Verborgen uit hover
                             'massa_ledig_voertuig': True,
                             'catalogusprijs': True
                         },
                         labels={
                             'brandstof_omschrijving': 'Brandstoftype', 
                             'massa_ledig_voertuig': 'Gewicht (kg)', 
                             'catalogusprijs': 'Prijs (€)',
                             'merk': 'Merk'
                         },
                         title=f"Trends voor {gekozen_merk}",
                         opacity=0.6,
                         color_discrete_map={
                             'Benzine': '#00BFFF',  
                             'Diesel': '#FF4500',   
                             'Hybride': '#32CD32',  
                             'LPG': '#FF1493',
                             'Elektrisch': '#FADA5E'
                         })
        fig.update_traces(marker=dict(size=5))
        
        # Legendatitel verzekeren
        fig.update_layout(legend_title_text='Brandstoftype')
        
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.subheader("Prijs Voorspeller")
        st.write("Voorspel de catalogusprijs op basis van massa middels Lineaire Regressie.")
        if len(filtered_df) > 5:
            X = filtered_df[['massa_ledig_voertuig']].values
            y = filtered_df['catalogusprijs'].values
            model = LinearRegression().fit(X, y)
            
            test_massa = st.number_input("Voer gewicht in (kg)", value=1200, key='gewicht_input_prijs')
            voorspelling = model.predict([[test_massa]])
            st.metric("Voorspelde Prijs", f"€{voorspelling[0]:,.2f}")
            st.write(f"Gemiddelde prijs in selectie: €{filtered_df['catalogusprijs'].mean():,.2f}")
        else:
            st.warning("Te weinig data voor een betrouwbaar model. Pas de filters aan!")
            
    st.divider()
    st.header("Project Logboek & Analyse")
    st.markdown("""
    ### Dataverkenning & Kwaliteit
    De data is afkomstig van de officiële RDW API. Tijdens de verkenning is geconstateerd dat de dataset
    veel 'NaN' waarden bevat bij de catalogusprijs voor oudere voertuigen. Deze zijn verwijderd om de
    reproduceerbaarheid van de analyse te waarborgen. Voor dit dashboard combineren we tevens de algemene 
    voertuigendataset met de brandstofdataset om brandstof-types inzichtelijk te maken.
    """)
    if st.checkbox("Toon ruwe data voor controle", key='ruwe_data_prijs'):
        st.dataframe(filtered_df)


# --- 4. HOOFDMENU (ROUTING) ---
try:
    st.sidebar.image("rdw.png", use_container_width=True) 
except:
    st.sidebar.info("RDW Logo niet gevonden.")
    
st.sidebar.markdown("**Groep 4:**")
st.sidebar.markdown("Juri van der Ster, Micha Bakker, Stijn Kooistra en Sai-Hong Tse")

st.sidebar.divider()    
st.sidebar.title("Navigatie")

keuze = st.sidebar.radio(
    "",
    [
        "Voertuig Prijs vs. Gewicht", 
        "Verbruik Lichte & Zware Auto's", 
        "CO₂ & Fijnstof Analyse", 
        "Brandstofverbruik, Emissies & Geluid"
    ]
)

st.sidebar.divider()

if keuze == "Voertuig Prijs vs. Gewicht":
    toon_prijs_dashboard()
elif keuze == "Verbruik Lichte & Zware Auto's":
    show_fuelconsump()
elif keuze == "CO₂ & Fijnstof Analyse":
    toon_co2_dashboard()
elif keuze == "Brandstofverbruik, Emissies & Geluid":
    toon_duurzaamheid_blog()